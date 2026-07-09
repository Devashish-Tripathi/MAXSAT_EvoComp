"""
MAXIMUM SATISFIABILITY (MAXSAT)
 
Author: Devashish Tripathi
Student ID: 3102563
Course: Evolutionary Computation
Term: March 2026

-----University of Birmingham-----
"""

###############
### imports ###
###############

import random
import time
import argparse
import os
import json
from typing import Optional
import numpy as np
try:
    import matplotlib.pyplot as plt
except:
    pass
########################
### helper functions ###
########################


def load_WDIMACS(fpath: str, debug: bool = False, question: int = 1) -> tuple[list[list[int]], tuple]:
    """
    Loads the WDIMACS file from the specified fpath and returns the contents\n
    INPUT:
        1) fpath: (str) path of the WDIMACS file (necessary)
        2) debug: whether to enable prints (will cause evaluation issue in docker) (optional: default False)
        2) question: what question number
    OUTPUT:
        returns:
            1) clauses: list of all clauses in the file as list of ints
            2) infovars: (tuple) a size 2 or 3 tuple containing n(no. of vars), m(no. of clauses) and if there, x.
    """
    clauses = []
    with open(fpath, 'r') as f:
        for line in f:
            # failsafe
            line = line.strip()
            if not line:
                continue
            # comment
            if line[0] == 'c':
                continue
            # file information
            elif line[0] == 'p':
                infovars = tuple(map(int, line.split()[2:]))
                n, m = infovars[0], infovars[1]
                if debug or question == 5:
                    print('number of variables:', n)
                    print('number of clauses:', m)
                if len(infovars) == 3:
                    x = infovars[2]
                    if debug:
                        print('x:', x)
            # clauses
            else:
                clauses.append([int(x) for x in line.split()[1:-1]])
                if debug:
                    print("clause loaded:", line)
    return clauses, infovars


def evaluate_population(population: np.ndarray, clauses: list[list[int]]) -> np.ndarray:
    """
    Evaluates all the clauses based on the current population and scores each individual\n
    INPUT:
        1) population: (np.array) population to be evaulated
        2) clauses: (list of lists of ints) list of clauses
    OUTPUT:
        returns scores: the number of clauses satisfied by each individual
    """
    pop_size = population.shape[0]
    scores = np.zeros(pop_size, dtype=int)
    for clause in clauses:
        sat_mask = np.zeros(pop_size, dtype=bool)
        for lit in clause:
            var_idx = abs(lit) - 1
            if lit > 0:
                sat_mask |= (population[:, var_idx] == 1)
            else:
                sat_mask |= (population[:, var_idx] == 0)

        scores += sat_mask.astype(int)

    return scores


def tournament_selection(population_size: int, population: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """
    Do tournament selection to select parents\n
    INPUT:
        1) population_size: (int) size of the population
        2) population: (np.array) population to be evaluated
        3) scores: the score the current population has
    OUTPUT:
        returns the better of the two randomly selected individuals. random selects if both have same score
    """
    i, j = random.sample(range(population_size), 2)
    if scores[i] > scores[j]:
        return population[i]
    elif scores[i] < scores[j]:
        return population[j]
    return population[random.choice([i, j])]


def evaluate_local(asg: np.ndarray, clauses: list[list[int]]) -> int:
    """
    Helper function to evaluate single individual in Local Search\n
    INPUT:
        1) asg: The assignment to
        2) clauses: The list of clauses
    OUTPUT:
        returns the number of clauses satisfied
    """
    count = 0
    for clause in clauses:
        sat = False
        for lit in clause:
            var_idx = abs(lit)-1
            if (lit > 0 and asg[var_idx] == 1) or (lit < 0 and asg[var_idx] == 0):
                sat = True
                break
        if sat:
            count += 1

    return count


def plot_experiments(args: argparse.ArgumentParser, scores: dict[int | float, list[int]], infovars: tuple[int]) -> None:
    """
    Plot Boxplots for each parameter setting and problem instance. Also saves summary stats\n
    INPUT:
        1) args: the input args. From them, uses fname, run, mutation_rate, crossover_rate, population_size and time_budget 
        2) scores: a dict of lists, where key is the experimented value and the values are the best scores over the 100 repetitions
        3) infovars: a tuple of n_variables, n_clauses
    """
    n_vars, n_clauses = infovars[0], infovars[1]

    if args.run == 'population':
        title = f'Instance {args.fname} with n_vars: {n_vars}, m_rate: {args.mutation_rate}, c_rate: {args.crossover_rate} and time: {args.time_budget} over pop'
    elif args.run == 'crossover':
        title = f'Instance {args.fname} with n_vars: {n_vars}, m_rate: {args.mutation_rate}, pop: {args.population_size} and time: {args.time_budget} over c_rate'
    else:
        title = f'Instance {args.fname} with n_vars: {n_vars}, pop: {args.population_size}, c_rate: {args.crossover_rate} and time: {args.time_budget} over m_rate'

    xlabels = {'population': 'Population_size',
               'crossover': 'Crossover Rate', 'mutation': 'Mutation Rate'}
    keys = list(scores.keys())
    data = [scores[k] for k in keys]

    plt.figure(figsize=(10, 6))
    plt.boxplot(data, tick_labels=[str(k) for k in keys], showmeans=True)
    plt.xlabel(xlabels[args.run])
    plt.ylabel(f'Number of Clauses (out of {n_clauses}) Satisfied')
    plt.title(title)
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    os.makedirs(f'results_{args.fname}', exist_ok=True)
    plt.savefig(f'results_{args.fname}/{args.run}.png', dpi=300)
    plt.close()

    summary = {}
    for key, val in scores.items():
        arr = np.array(val, dtype=float)
        summary[str(key)] = {
            "runs": int(len(arr)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "min": int(np.min(arr)),
            "max": int(np.max(arr)),
            "q1": float(np.percentile(arr, 25)),
            "q3": float(np.percentile(arr, 75)),
        }
    with open(f'results_{args.fname}/{args.run}_summary.json', 'w') as f:
        json.dump(summary, f, indent=4)

##########################
### exercise functions ###
##########################


def check_satisfiability(assignment: str | np.ndarray, clause: str | list[int]) -> int:
    """
    Exercise 1. Implements a satisfiability checker which given a clause and an assignment determines whether the clause is satisified by the assignment \n
    INPUT:
            1) assignment: as described in args. Reused in Exercise 3, where it is a np.array
            2) clause: as described in args, but can be a str or a list of ints
    OUTPUT:
        returns 1 if the clause is satisified, and 0 otherwise
    """
    if type(assignment) is str:
        assignment = [int(x) for x in assignment]
    if type(clause) is str:
        clause = [int(x) for x in clause.strip().split()[1:-1]]

    for literal in clause:
        val = assignment[abs(literal)-1]
        # since a clause is full of OR, if one value is 1, whole is 1
        if (literal > 0 and val) or (literal < 0 and not val):
            return 1
    return 0


def import_MAXSAT(assignment: str, wdimacs: str, root: str, debug: bool) -> int:
    """
    Exercise 2. Implements a satisfiability checker which given a clause and a wdimacs file determines the number of clauses in the file satisfied by the assignment \n
    INPUT:
            1) assignment: as described in args
            2) wdimacs: as described in args
            3) root: as described in args
            4) debug: as described in args
    OUTPUT:
        returns the number of clauses in the file satisifed by the assignment
    """
    clauses, _ = load_WDIMACS(os.path.join(root, wdimacs), debug)
    count = 0
    for clause in clauses:
        count += check_satisfiability(assignment, clause)
    return count


def MAXSAT_solver(args: argparse.ArgumentParser) -> Optional[list]:
    """
    Exercise 3. Implements an evolutionary algorithm for the MAXSAT problem \n
    INPUT: Uses input args. From them, makes use of:
            1) wdimacs: as described in args
            2) root: as described in args
            3) time_budget: as described in args
            4) repetitions: as described in args
            5) debug: as described in args
            6) plot: as described in args
            6) question: as described in args
    OUTPUT:
        one line per repetition of the following values separated by tabspace \n
            t\tnsat\txbest\t
        where 
            t: runtime measured as number of generations * population_size; 
            nsat: number of satisfied clauses in the returned solution; 
            xbest: solution found by the algorithm
    """

    debug = args.debug
    time_budget = args.time_budget
    repetitions = args.repetitions
    population_size = args.population_size
    mutation_rate = args.mutation_rate
    crossover_rate = args.crossover_rate

    clauses, infovars = load_WDIMACS(
        os.path.join(args.root, args.wdimacs), debug, args.question)
    n_vars, n_clauses = infovars[0], infovars[1]
    best_scores = []
    for rep in range(1, repetitions+1):

        # intialise random population (and get initial scores)
        population = np.random.randint(0, 2, (population_size, n_vars))
        scores = evaluate_population(population, clauses)
        best_idx = np.argmax(scores)
        xbest = population[best_idx].copy()
        best_score = int(scores[best_idx])  # MAXIMISE to n_clauses
        curr_gen = 1
        starttime = time.time()
        while time.time()-starttime < time_budget and best_score < n_clauses:
            # while time.time()-starttime < time_budget:
            # print('here')
            # breeding
            children = np.empty((population_size, n_vars), dtype=int)
            for i in range(population_size):
                # select the parents (via Tournament Selection)
                p1 = tournament_selection(population_size, population, scores)
                p2 = tournament_selection(population_size, population, scores)
                # crossover (uniform following P C Chu and J E Beasley 1998 with crossover rate)
                if np.random.rand() < crossover_rate:
                    mask = np.random.rand(len(p1)) < 0.5
                    child = np.where(mask, p1, p2)
                else:
                    child = p1.copy()
                # introduce mutation in random bits with probability
                mask = np.random.rand(len(child)) < mutation_rate
                child[mask] = 1 - child[mask]
                children[i] = child

            # replace the population
            child_scores = evaluate_population(children, clauses)
            combined = np.vstack([population, children])
            combined_scores = np.concatenate([scores, child_scores])
            sort_order = np.argsort(combined_scores)[::-1]
            population = combined[sort_order][:population_size]
            scores = combined_scores[sort_order][:population_size]

            if scores[0] > best_score:
                best_score = int(scores[0])
                xbest = population[0].copy()

            # Do a Local Search every 100 generations by flipping out all bits and evaluating
            if curr_gen % 100 == 0:
                for i in range(n_vars):
                    xbest[i] = 1 - xbest[i]
                    new_score = evaluate_local(xbest, clauses)
                    if new_score > best_score:
                        best_score = new_score
                        population[0] = xbest.copy()
                        scores[0] = best_score
                    else:
                        # revert flip if no improvement
                        xbest[i] = 1 - xbest[i]
            curr_gen += 1

        t = curr_gen * population_size
        xbest = ''.join(map(str, xbest.tolist()))
        if debug and not args.plot:
            print("Repetition:", rep)
        if not args.question == 5:
            print(f"{t}\t{best_score}\t{xbest}")
        if args.plot:
            best_scores.append(best_score)

    if args.plot:
        return best_scores, infovars


###################
### runner code ###
###################

if __name__ == "__main__":

    # Input Arguments: General
    parser = argparse.ArgumentParser()
    parser.add_argument('-question', type=int,
                        help='[Q: 1, 2, 3, 5] the question no.')
    parser.add_argument(
        '-assignment', help='[Q: 1, 2]an assignment as a bitstring', default="", type=str)
    parser.add_argument('-clause',
                        help='[Q: 1] a clause description, a seq where the first value is ignored; '
                        'a positive value indicates a positive and a negative value value indicated a negative literal;'
                        'indices start from 1; a clause representation is completed by 0.',
                        default="", type=str)
    parser.add_argument('-wdimacs', help='[Q: 2, 3] name of a file on WDIMACS format;'
                        'line begins with letter c: comment; line begins with p: of form "cnf n m x" where n is number of variables, m is number of clauses, x is optional param;'
                        'all other lines describe a clause similar to the arg "-clause"',
                        default="example.wcnf", type=str)
    parser.add_argument('-root', type=str, default="./",
                        help="root path from where to fetch the WDIMACS file named in '-wdimacs'")
    parser.add_argument('-time_budget', type=int,
                        help='[Q: 3] number of seconds per repetition', default=1)
    parser.add_argument('-repetitions', type=int,
                        help='[Q: 3] number of repetitions of the algorithm', default=100)
    parser.add_argument('-debug', action='store_true',
                        help='[Q: 2, 3] type to enable prints for sanity checks. would certainly cause issues in docker evaluations')

    # Input Arguments: Evolutionary Algorithm
    parser.add_argument('-population_size', type=int, default=500,
                        help='[Q: 3] Population size for the EA. Defaults to 500')
    parser.add_argument('-mutation_rate', type=float, default=0.05,
                        help='[Q: 3] Mutation Rate for the EA. Defaults to 0.05')
    parser.add_argument('-crossover_rate', type=float, default=0.8,
                        help='[Q: 3] Crossover Rate for the EA. Defaults to 0.8')

    # Input Arguments: Exercise 5
    parser.add_argument('-plot', action='store_true',
                        help='[Q:5] when running MAXSAT solver, whether to plot the plots')
    parser.add_argument('-fname', type=str, default="",
                        help='[Q:5] the filename of the instance used')
    parser.add_argument('-run', type=str, default="",
                        help='[Q:5] the variable changed')

    args = parser.parse_args()
    if not args.wdimacs.endswith(".wcnf"):
        args.wdimacs += ".wcnf"

    if args.question == 1:
        print(check_satisfiability(args.assignment, args.clause))

    elif args.question == 2:
        print(import_MAXSAT(args.assignment, args.wdimacs, args.root, args.debug))

    elif args.question == 3:
        MAXSAT_solver(args)

    elif args.question == 5:
        pop_sizes = {100: None, 200: None, 500: None, 1000: None}
        c_rates = {0.1: None, 0.5: None, 0.8: None, 1: None}
        m_rates = {0.05: None, 0.1: None, 0.25: None, 0.5: None}

        print('Population Size experiments.')
        args.crossover_rate, args.mutation_rate = 0.8, 0.05
        for pop_size in pop_sizes.keys():
            args.population_size = pop_size
            print('Current Population: ', pop_size)
            sttime = time.time()
            pop_sizes[pop_size], infovars = MAXSAT_solver(args)
            print(f"Seconds elapsed: {time.time()-sttime}")
        args.run = 'population'
        plot_experiments(args, pop_sizes, infovars)
        print()

        print('Crossover Rate experiments')
        args.population_size, args.mutation_rate = 500, 0.05
        for c_rate in c_rates.keys():
            args.crossover_rate = c_rate
            print('Current Rate: ', c_rate)
            c_rates[c_rate], infovars = MAXSAT_solver(args)
        args.run = 'crossover'
        plot_experiments(args, c_rates, infovars)
        print()

        print('Mutation Rate experiments')
        args.crossover_rate, args.population_size = 0.8, 500
        for m_rate in m_rates.keys():
            args.mutation_rate = m_rate
            print('Current Rate: ', m_rate)
            m_rates[m_rate], infovars = MAXSAT_solver(args)
        args.run = 'mutation'
        plot_experiments(args, m_rates, infovars)
        print()
