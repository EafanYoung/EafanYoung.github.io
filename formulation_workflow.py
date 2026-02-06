# This script defines a `formulation-based` workflow to solve optimization problems.
# The workflow consists of the following steps:
#
# 1. Decomposition of the optimization problem into objectives, constraints and decision variables
#    The ComponentExtractor is run k_c times to produce multiple candidates.
#    The ComponentExtractionVerifier then selects the best candidate for the next step.
# 2. Formulation of the optimization problem
#    The FormulatorAgent is run k_f times to produce multiple candidates.
#    The FormulationVerifier then selects the best candidate for the next step.
# 3. Implementation of the optimization model
#    This includes a feedback loop, with errors found during code execution sent to the agent for reflection.


# ---------------------------------------------------------------------------- #
# ---------------------------- L I B R A R I E S ----------------------------- #
# ---------------------------------------------------------------------------- #
# Standard libraries
import collections
import copy
import openai
from typing import Type

# Agents
from nl2opt.agents import (
    ComponentExtractor,
    ComponentExtractionVerifier,
    FormulatorAgent,
    FormulationVerifier,
    ProgrammerAgent,
)
from nl2opt.utils import get_optimal_value_from_trajectory

# ---------------------------------------------------------------------------- #


# ---------------------------------------------------------------------------- #
# ----------------------------- W O R K F L O W ------------------------------ #
# ---------------------------------------------------------------------------- #
def formulation_workflow(
    client: Type[openai.Client],
    llm: str,
    seed: int,
    temperature: float,
    top_p: float,
    description: str,
    traj_log: dict,
    solver: str = "Pyomo",
    max_calls: int = 3,
    majority_voting: bool = False,
    verifier_llm: str = None,
    verifier_temperature: float = None,
    k_c: int = 1,
    k_f: int = 1,
):
    """
    Implements formulation-based workflow to solve optimization problems. This workflow
    consists in first decomposing the optimization problems into separate components
    (objectives, constraints, and decision variables), then formulating the optimization
    problem, and finally implementing the optimization model using the solver
    desired by the end user.
    :param client: LLM client
    :param llm: llm name
    :param seed: seed used for llm calls
    :param temperature: temperature used for llm calls
    :param top_p: top_p used for llm calls
    :param description: description of the optimization problem (natural language)
    :param traj_log: pre-initialized dictionary used to describe end-to-end trajectory
        created when solving the optimization problem
    :param solver: optimization solver defined by end user
    :param max_calls: maximum number of iterations (LLM debug calls) for each agent.
    :param majority_voting: if True, use majority voting across multiple solvers.
    :param verifier_llm: optional separate LLM for verifier agents.
    :param verifier_temperature: optional separate temperature for verifier agents.
    :param k_c: number of component extraction candidates to generate. The
        ComponentExtractionVerifier will select the best one. Defaults to 1.
    :param k_f: number of formulation candidates to generate. The
        FormulationVerifier will select the best one. Defaults to 1.
    Returns dictionary describing end-to-end trajectory created when solving the optimization problem
    and dictionary with outputs of each step in the workflow.
    """

    step_outputs = {}

    # Use verifier_llm if provided, otherwise use the same llm for verifiers
    verifier_model = verifier_llm if verifier_llm is not None else llm
    # Use verifier_temperature if provided, otherwise use the same temperature for verifiers
    verifier_temp = verifier_temperature if verifier_temperature is not None else temperature

    # First we initialize the agents
    # Generator agents use the main llm and temperature
    component_extractor = ComponentExtractor(
        client=client, llm=llm, temperature=temperature, seed=seed, top_p=top_p, max_calls=max_calls
    )
    formulator = FormulatorAgent(
        client=client, llm=llm, temperature=temperature, seed=seed, top_p=top_p, max_calls=max_calls
    )
    programmer = ProgrammerAgent(
        client=client, llm=llm, solver=solver, temperature=temperature, seed=seed, top_p=top_p, max_calls=max_calls
    )

    # Verifier agents use verifier_llm and verifier_temperature (or defaults if not specified)
    component_extraction_verifier = ComponentExtractionVerifier(
        client=client, llm=verifier_model, temperature=verifier_temp, seed=seed, top_p=top_p, max_calls=max_calls
    )
    formulation_verifier = FormulationVerifier(
        client=client, llm=verifier_model, temperature=verifier_temp, seed=seed, top_p=top_p, max_calls=max_calls
    )

    # ---- Stage 1: Component Extraction with k_c candidates ---- #
    component_candidates = []
    component_traj_logs = []
    for _ in range(k_c):
        candidate_traj_log = copy.deepcopy(traj_log)
        pf, candidate_traj_log = component_extractor.generate_reply(
            description=description, traj_log=candidate_traj_log
        )
        component_candidates.append(pf)
        component_traj_logs.append(candidate_traj_log)

    # Verifier selects the best candidate from k_c extractions
    problem_formulation, traj_log = component_extraction_verifier.generate_reply(
        description=description,
        candidates=component_candidates,
        traj_log=traj_log,
    )

    # ---- Stage 2: Formulation with k_f candidates ---- #
    formulation_candidates = []
    formulation_traj_logs = []
    for _ in range(k_f):
        candidate_traj_log = copy.deepcopy(traj_log)
        pf, candidate_traj_log = formulator.generate_reply(
            description=description, problem_formulation=copy.deepcopy(problem_formulation),
            traj_log=candidate_traj_log,
        )
        formulation_candidates.append(pf)
        formulation_traj_logs.append(candidate_traj_log)

    # Verifier selects the best candidate from k_f formulations
    problem_formulation, traj_log = formulation_verifier.generate_reply(
        description=description,
        candidates=formulation_candidates,
        traj_log=traj_log,
    )

    # ---- Stage 3: Implementation ---- #
    if majority_voting:
        solvers = ["Pyomo", "gurobipy", "pyscipopt", "cvxpy", "docplex"]
        traj_log, final_code, teacher_demos = solve_majority_voting(
            solvers, client, llm, temperature, seed, top_p, max_calls, problem_formulation, traj_log
        )
    else:
        traj_log, final_code, teacher_demos = programmer.generate_reply(problem_formulation, traj_log)

    # Retrieving components, LaTeX formulation and code
    step_outputs["components"] = copy.deepcopy(problem_formulation["components"])
    step_outputs["verified_components"] = copy.deepcopy(problem_formulation["verified_components"])
    step_outputs["formulation"] = copy.deepcopy(problem_formulation["formulation"])
    step_outputs["verified_formulation"] = copy.deepcopy(problem_formulation["verified_formulation"])
    step_outputs["code"] = copy.deepcopy(final_code)
    step_outputs["code_demos"] = copy.deepcopy(teacher_demos)
    step_outputs["formulation_demos"] = copy.deepcopy(problem_formulation)

    return traj_log, step_outputs


def solve_majority_voting(
    solvers: list, client, llm, temperature, seed, top_p, max_calls, problem_formulation, traj_log
):
    all_solutions = []
    all_codes = []
    all_demos = []
    all_traj_logs = []  # ph to return at least one traj log if not all executions fail
    solution_dict = {}
    for solver in solvers:
        programmer = ProgrammerAgent(
            client=client, llm=llm, solver=solver, temperature=temperature, seed=seed, top_p=top_p, max_calls=max_calls
        )

        try:
            # Calling agent and executing code
            this_traj_log = copy.deepcopy(traj_log)
            this_traj_log, code, teacher_demos = programmer.generate_reply(problem_formulation, this_traj_log)
            this_solution = get_optimal_value_from_trajectory(this_traj_log)
            solution_dict[solver] = {
                "solution": copy.deepcopy(this_solution),
                "model": copy.deepcopy(code)
            }
            if this_solution is not None:
                all_solutions.append(round(this_solution, 3))
                all_traj_logs.append(this_traj_log)
                all_codes.append(code)
                all_demos.append(teacher_demos)
        except Exception as e:
            print(f"Problem not solved for {solver}: {str(e)}")
            solution_dict[solver] = {
                "solution": None,
                "model": ""
            }

    if len(all_solutions) == 0:
        raise Exception("Problem not solved for any modeling language.")
    counter = collections.Counter(all_solutions)
    most_common_solution = counter.most_common(1)[0][0]
    print(f"Solutions: {all_solutions}. Most common solution: {most_common_solution}")
    sample_code_idx = all_solutions.index(most_common_solution)
    traj_log = all_traj_logs[sample_code_idx]
    code = all_codes[sample_code_idx]
    teacher_demos = all_demos[sample_code_idx]
    traj_log["all_solutions"] = solution_dict

    return traj_log, code, teacher_demos


# ---------------------------------------------------------------------------- #
