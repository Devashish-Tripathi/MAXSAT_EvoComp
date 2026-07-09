# Evolutionary MAXSAT Solver

An implementation of an **Evolutionary Algorithm (EA)** for the **Maximum Satisfiability (MAXSAT)** problem, developed as part of the *Evolutionary Computation* course at the University of Birmingham for the January 2026 term.

**Result:** 25/25 (Full Marks)


## Project Structure

```
.
├── dxt563.py              # Main implementation
├── Dockerfile             # Docker configuration
└── report.pdf             # Report containing algorithm and experiments
```

The accompanying report contains:

- Algorithm description
- Pseudocode
- Experimental setup
- Hyperparameter analysis
- Benchmark evaluation
- Discussion of results


## Evolutionary Algorithm

Each repetition performs the following steps:

1. Generate a random binary population
2. Evaluate fitness by counting satisfied clauses
3. Select parents using Tournament Selection
4. Generate offspring using Uniform Crossover following [2]
5. Apply Bit-flip Mutation
6. Combine parents and offspring
7. Keep the best individuals (elitism)
8. Every 100 generations perform a Local Search on the current best solution
9. Stop when either
   - all clauses are satisfied, or
   - the time budget expires.

Fitness is defined as the "Number of satisfied clauses."

---

## Hyperparameters

The experiments were performed by fixing two hyperparameters and tuning the third, with 100 repetitions of each setting, totalling 1200 experiments per instance.

| Parameter | Description | Grid Values | Preset Value when fixed |
|-----------|-------------|-------------|-------------|
| Population Size | Number of individuals |100, 200, 500, 1000| 500 |
| Mutation Rate | Probability of flipping each bit |0.05, 0.1, 0.25, 0.5|0.05|
| Crossover Rate | Probability of performing bitwise uniform crossover |0.1, 0.5, 0.8, 1|0.8|

---

## Instances

The EA was evaluated on the following MSE-17 [1] instances, with the time budget adjusted according to their size:
| Instance | Number of Clauses | Number of Variables | Time Budget |
|-----------|-------------|-------------|-------------|
reversi/rev66-50 | 261744 | 43322 | 1 |
hs-timetabling/SouthAfricaWoodlands2009 | 528321 | 160572 | 1 |
aes/sbox_4 | 387 | 147 | 3 |
bcp-syn/normalised-saucier | 6322 | 6207 | 3 |
maxclique/brock200_1 | 5266 | 200 | 3 |
extension-enforcement/extension-enforcement_strict_com_100_0.05_0_30_3 | 168070 | 14000 | 5 |
min-fill/MinFill_R3_huck | 2321 | 200 | 5 |

---

## General Observations

General observations _across the evaluated benchmarks_ included:

- Time budget and population size are the key factors determining how the algorithm performs, with a higher time budget (around 5) and a lower population (<500) appearing to be beneficial.
- Lower mutation rates fared better, encouraging rates as low as 0.05 to introduce beneficial mutations.
- Higher crossover rates generally improved performance, with little performance difference between rates such as 0.8 and 1, encouraging the rate to be set at 0.8 to preserve the better solutions.
- Periodic local search improved convergence on several instances.

---

## Example Usage

### Exercise 1

```bash
python dxt563.py \
    -question 1 \
    -assignment 0000 \
    -clause "0.5 2 1 -3 -4 0"
```

### Exercise 2

```bash
python dxt563.py \
    -question 2 \
    -wdimacs example.wcnf \
    -assignment 0000
```

### Exercise 3

```bash
python dxt563.py \
    -question 3 \
    -wdimacs example.wcnf \
    -time_budget 3 \
    -repetitions 5
```

### DockerFile

```bash
docker build . -t ec2025cw2-dxt563
docker run --platform=linux/amd64 ec2025cw2-dxt563
```
---

## References

- [1] Carlos Ansotegui et al. MaxSAT Evaluation 2017: Solver and Benchmark Descriptions. eng. Nov. 2017. url: http://hdl.handle.net/10138/228949.
- [2] P C Chu and J E Beasley. “Constraint handling in genetic algorithms: The set partitioning problem”. en. In: J. Heuristics 4.4 (Dec. 1998), pp. 323–357.
- [3] Evolutionary Computation Course January 2026, University of Birmingham

---

## Author

**Devashish Tripathi**
