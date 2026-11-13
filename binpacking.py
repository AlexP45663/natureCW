import numpy as np
from numpy.typing import NDArray




class Problem():
    
    def __init__(self, bpp: int):
        
        match bpp:
            case 1:
                self.name = "BPP1"
                self.n_bins = 12
                self.n_items = 600
                self.itm_weights = np.array([2*i + 1 for i in range(1, self.n_items + 1)], dtype=np.float64)
            case 2:
                self.name = "BPP2"
                self.n_bins = 40
                self.n_items = 400
                self.itm_weights = np.array([2*i + 1 for i in range(1, self.n_items + 1)], dtype=np.float64)
            case _:
                raise ValueError(f"invalid BPP number: ", bpp)
    
    @classmethod 
    def create_problem(cls, name: str, n_bins: int, n_items: int, itm_weights: NDArray[np.float64]):
        name = name
        n_bins = n_bins
        n_items = n_items
        itm_weights = itm_weights


class Experiment():
    
    def __init__(self, name: str, evaporation_rate: float , n_ants: int, n_trials: int, max_evaluations: int):
        
        self.evaporation_rate = evaporation_rate
        self.n_ants = n_ants
        self.n_trials = n_trials
        self.max_evals = max_evaluations
        self.name = name
        
    def run(self, problem: Problem, terminal_logs = False) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        n_runs = self.max_evaluations // self.n_ants
       
        best_paths = np.empty((self.n_trials, problem.n_items), dtype=np.int64)
        best_fitnesses = np.empty(self.n_trials, dtype=np.float64)
        for i in range(self.n_trials):
            #print(f"run-experiment| start trial {i}")
    
            
            p_matrix = generate_random_pheromones(problem=problem)
            for _ in range(n_runs):
    
                paths, fitnesses = generate_paths(n_paths=self.paths_per_eval, problem=problem, p_matrix=p_matrix)
                
                update_pheromones(evaporation_rate=self.evaporation_rate, paths=paths, fitnesses=fitnesses, p_matrix=p_matrix)
    
            min_fitness_index = np.argmin(fitnesses)
            best_paths[i] = paths[min_fitness_index].copy()
            best_fitnesses[i] = fitnesses[min_fitness_index]
            #print(f"run-experiment| end trial {i}")
        #print(f"run-experiment| end")
        self.best_paths_last = best_paths
        self.best_fitnesses_last = best_fitnesses
        return best_paths, best_fitnesses
        
    
    
def run_experiment(n_trials: int, max_evals: int, evaporation_rate: np.float64, paths_per_eval: int, problem: Problem) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    
    n_runs = max_evals // paths_per_eval
    
    best_paths = np.empty((n_trials, problem.n_items), dtype=np.int64)
    best_fitnesses = np.empty(n_trials, dtype=np.float64)
    
    for i in range(n_trials):
        print(f"run-experiment| start trial {i}")

        
        p_matrix = generate_random_pheromones(problem=problem)
        for _ in range(n_runs):

            paths, fitnesses = generate_paths(n_paths=paths_per_eval, problem=problem, p_matrix=p_matrix)
            
            update_pheromones(evaporation_rate=evaporation_rate, paths=paths, fitnesses=fitnesses, p_matrix=p_matrix)

        min_fitness_index = np.argmin(fitnesses)
        best_paths[i] = paths[min_fitness_index].copy()
        best_fitnesses[i] = fitnesses[min_fitness_index]
        print(f"run-experiment| end trial {i}")
    print(f"run-experiment| end")
    return best_paths, best_fitnesses
    

    
def print_results(problem: Problem, best_fitnesses):
    
    print(f"Problem: {problem.name}")
    
    for i in range(len(best_fitnesses)):
        
        print(f"Experiment {i+1} lowest fitness values:")
        for j in range(len(best_fitnesses[i])):
            print(f"Trial {j+1}: {best_fitnesses[i][j]}")
            
        print(f"overall best fitness: {best_fitnesses[i].min()}")
        
        
    
    
def run_problem(max_evals: int, problem: Problem):
    print("run-problem start")

    paths_per_eval = (50,10)
    evaporation_rates = (0.05, 0.3)

    n_trials = 5

    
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
                )

            best_paths[experiment] = paths
            best_fitnesses[experiment] = fitnesses

            experiment += 1
            

    np.save(f"{problem.name}_paths.npy", best_paths)
    np.save(f"{problem.name}_fitnesses.npy", best_fitnesses)
    
    print("run-problem end")
    return best_paths, best_fitnesses
    







       




def generate_random_pheromones(problem: Problem) -> NDArray[np.float64]:
    return np.random.uniform(0.000001, 0.999999, (problem.n_items, problem.n_bins))

def generate_paths(n_paths: int, problem: Problem, p_matrix: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    
    paths = np.empty((n_paths, problem.n_items), dtype=np.int64)
    path_fitnesses = np.empty(n_paths, dtype=np.float64)
    
    for i in range(n_paths):
        paths[i] = find_path(p_matrix=p_matrix)
        path_fitnesses[i] = evaluate_path(problem=problem, path=paths[i])
    
    return (paths, path_fitnesses)

def update_pheromones(evaporation_rate: np.float64, paths: NDArray[np.int64], fitnesses: NDArray[np.float64], p_matrix: NDArray[np.float64]) -> None:
    
    for path, fitness in zip(paths, fitnesses):
        deposit = 100 / (fitness + 1)
        
        for item, bin in enumerate(path):
            p_matrix[item, bin] += deposit
            
    p_matrix *= (1-evaporation_rate)

def find_path(p_matrix: NDArray[np.float64]) -> NDArray[np.int64]:
    path = np.empty(len(p_matrix), dtype=np.int64)
    
    for i in range(len(p_matrix)):
        path[i] = pick_bin(pheromones=p_matrix[i])
    
    
    return path

def pick_bin(pheromones: NDArray[np.float64]) -> np.int64:
    probabilities = pheromones / pheromones.sum()
    return np.random.choice(len(pheromones), p=probabilities)


def evaluate_path(problem: Problem, path: NDArray[np.int64]) -> np.float64:
    
    bin_weights = np.zeros(problem.n_bins, dtype=np.float64)
    
    
    for item, bin in enumerate(path):
        bin_weights[bin] += problem.itm_weights[item]
    
    return bin_weights.max() - bin_weights.min()
        

        
    


if __name__ == "__main__":
    max_evals = 10000
    bp_problem_1 = Problem(1)
    bp_problem_2 = Problem(2)
    paths_1, fitnesses_1 = run_problem(max_evals=max_evals, problem=bp_problem_1)
    paths_2, fitnesses_2 = run_problem(max_evals=max_evals, problem=bp_problem_2)
    print_results(problem=bp_problem_1, best_fitnesses=fitnesses_1)
    print_results(problem=bp_problem_2, best_fitnesses=fitnesses_2)


