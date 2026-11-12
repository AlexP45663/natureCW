from enum import Enum
import numpy as np
from numpy.typing import NDArray




class BPP(Enum):
    BPP1 = (12, 600)
    BPP2 = (40, 400)
    
    def __new__(cls, n_bins, n_items):
        obj = object.__new__(cls)
        obj._value_ = (n_bins, n_items)
        obj.n_bins = n_bins
        obj.n_items = n_items
        return obj



    
def print_results(problem: BPP, best_fitnesses):
    
    print(f"Problem: {problem.name}")
    
    for i in range(len(best_fitnesses)):
        
        print(f"Experiment {i+1} lowest fitness values:")
        for j in range(len(best_fitnesses[i])):
            print(f"Trial {j+1}: {best_fitnesses[i][j]}")
            
        print(f"overall best fitness: {best_fitnesses[i].min()}")
        
        
    
    
def run_problem(max_evals: int, problem: BPP):
    print("run-problem start")

    paths_per_eval = (50,10)
    evaporation_rates = (0.05, 0.3)

    n_trials = 5
    weights = generate_item_weights(problem=problem)
    
    best_paths = np.empty((4, n_trials, problem.n_items), dtype=np.int64)
    best_fitnesses = np.empty((4, n_trials), dtype=np.float64)
    experiment = 0
    
    for p in paths_per_eval:
        for e in evaporation_rates:
        
            paths, fitnesses = run_experiment(
                n_trials=n_trials, 
                max_evals=max_evals, 
                evaporation_rate=e, 
                paths_per_eval=p, 
                problem=problem,
                weights=weights
                )

            best_paths[experiment] = paths
            best_fitnesses[experiment] = fitnesses

            experiment += 1
            

    np.save(f"{problem.name}_paths.npy", best_paths)
    np.save(f"{problem.name}_fitnesses.npy", best_fitnesses)
    
    print("run-problem end")
    return best_paths, best_fitnesses
    
def generate_item_weights(problem: BPP) -> NDArray[np.float64]:
    if problem == BPP.BPP1:
        weights = np.array([2*i + 1 for i in range(1, problem.n_items + 1)], dtype=np.float64)
    elif problem == BPP.BPP2:
        weights = np.array([(i*i) / 4 for i in range(1, problem.n_items + 1)], dtype=np.float64) 
    return weights





def run_experiment(n_trials: int, max_evals: int, evaporation_rate: np.float64, paths_per_eval: int, problem: BPP, weights: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    print(f"run-experiment| start")
    n_runs = max_evals // paths_per_eval
    
    best_paths = np.empty((n_trials, problem.n_items), dtype=np.int64)
    best_fitnesses = np.empty(n_trials, dtype=np.float64)
    
    for i in range(n_trials):
        print(f"run-experiment| start trial {i}")

        
        p_matrix = generate_random_pheromones(problem=problem)
        for _ in range(n_runs):

            paths, fitnesses = generate_paths(n_paths=paths_per_eval, problem=problem, p_matrix=p_matrix, weights=weights)
            
            update_pheromones(evaporation_rate=evaporation_rate, paths=paths, fitnesses=fitnesses, p_matrix=p_matrix)

        min_fitness_index = np.argmin(fitnesses)
        best_paths[i] = paths[min_fitness_index].copy()
        best_fitnesses[i] = fitnesses[min_fitness_index]
        print(f"run-experiment| end trial {i}")
    print(f"run-experiment| end")
    return best_paths, best_fitnesses
    
       




def generate_random_pheromones(problem: BPP) -> NDArray[np.float64]:
    return np.random.uniform(0.000001, 0.999999, (problem.n_items, problem.n_bins))

def generate_paths(n_paths: int, problem: BPP, p_matrix: NDArray[np.float64], weights: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    
    paths = np.empty((n_paths, problem.n_items), dtype=np.int64)
    path_fitnesses = np.empty(n_paths, dtype=np.float64)
    
    for i in range(n_paths):
        paths[i] = find_path(n_items=problem.n_items, p_matrix=p_matrix)
        path_fitnesses[i] = evaluate_path(n_bins=problem.n_bins, path=paths[i], weights=weights)
    
    return (paths, path_fitnesses)

def update_pheromones(evaporation_rate: np.float64, paths: NDArray[np.int64], fitnesses: NDArray[np.float64], p_matrix: NDArray[np.float64]) -> None:
    
    for path, fitness in zip(paths, fitnesses):
        deposit = 100 / (fitness + 1)
        
        for item, bin in enumerate(path):
            p_matrix[item, bin] += deposit
            
    p_matrix *= (1-evaporation_rate)

def find_path(n_items: int, p_matrix: NDArray[np.float64]) -> NDArray[np.int64]:
    path = np.empty(n_items, dtype=np.int64)
    
    for i in range(n_items):
        path[i] = pick_bin(pheromones=p_matrix[i])
    
    
    return path

def pick_bin(pheromones: NDArray[np.float64]) -> np.int64:
    probabilities = pheromones / pheromones.sum()
    return np.random.choice(len(pheromones), p=probabilities)


def evaluate_path(n_bins: int, path: NDArray[np.int64], weights: NDArray[np.float64]) -> np.float64:
    
    bin_weights = np.zeros(n_bins, dtype=np.float64)
    
    
    for item, bin in enumerate(path):
        bin_weights[bin] += weights[item]
    
    return bin_weights.max() - bin_weights.min()
        

        
    


if __name__ == "__main__":
    max_evals = 10000
    p1 = BPP.BPP1
    p2 = BPP.BPP2
    paths1, fitnesses1 = run_problem(max_evals=max_evals, problem=p1)
    paths2, fitnesses2 = run_problem(max_evals=max_evals, problem=p2)
    print_results(problem=p1, best_fitnesses=fitnesses1)
    print_results(problem=p2, best_fitnesses=fitnesses2)


