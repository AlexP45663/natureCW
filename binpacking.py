from __future__ import annotations

import numpy as np
import time
import os
from tabulate import tabulate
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
                self.itm_weights = np.array([(i*i) / 4 for i in range(1, self.n_items + 1)], dtype=np.float64)

            case _:
                raise ValueError(f"invalid BPP number: ", bpp)
    
    @classmethod 
    def create_problem(cls, name: str, n_bins: int, n_items: int, itm_weights: NDArray[np.float64]) -> Problem:
        obj = cls.__new__(cls)
        obj.name = name
        obj.n_bins = n_bins
        obj.n_items = n_items
        obj.itm_weights = itm_weights

        return obj

        
    
    def run(self, experiments: list[Experiment], terminal_logs: bool = False) -> None:
        if terminal_logs:
            
            exp_names = "Experiments: " + experiments[0].name
            for i in range(1, len(experiments)):
                exp_names += ", " + experiments[i].name
                
            self.print()
            print(exp_names)
            
            
        folder = f"results/{self.name}"
        os.makedirs(folder, exist_ok=True)
        
        for exp in experiments:
            result = exp.run(problem=self, terminal_logs=terminal_logs)
            result.save(experiment=exp, filename=f"{folder}/{exp.name}.npz")



        if terminal_logs:  
            print(f"Finished executing Problem {self.name}")
    
    
    def generate_random_pheromones(self) -> NDArray[np.float64]:
        return np.random.uniform(0.000001, 0.999999, (self.n_items, self.n_bins))
    
    

    
    
    def print(self) -> None:
        print(
            f"Executing Problem: {self.name}\n"
            f"Number of bins: {self.n_bins}\n"
            f"Number of items: {self.n_items}")


class Experiment():
    
    def __init__(self, name: str, evaporation_rate: float , n_ants: int, n_trials: int, max_evaluations: int):
        
        self.evaporation_rate = evaporation_rate
        self.n_ants = n_ants
        self.n_trials = n_trials
        self.max_evaluations = max_evaluations
        self.name = name


  
    def run(self, problem: Problem, terminal_logs: bool = False) -> ExperimentResults:
        
        if terminal_logs:
            self.print()
        
        n_iterations = self.max_evaluations // self.n_ants
        results = ExperimentResults(n_trials=self.n_trials, n_iterations=n_iterations)
       

        
        for trial in range(self.n_trials):

            
            
            start_time = time.perf_counter()
            p_matrix = problem.generate_random_pheromones()
       
            
            for iter in range(n_iterations):
    
                paths, fitnesses = generate_paths(n_paths=self.n_ants, problem=problem, p_matrix=p_matrix)
                
                update_pheromones(evaporation_rate=self.evaporation_rate, paths=paths, fitnesses=fitnesses, p_matrix=p_matrix)
                
                
            
                results.best_fitnesses[trial, iter] = fitnesses.min()
                results.mean_fitnesses[trial, iter] = fitnesses.mean()
               
          
                


            end_time = time.perf_counter()
            results.execution_times[trial] = end_time - start_time


            if terminal_logs:
                print(f"Trial {trial + 1} completed in {results.execution_times[trial]:,.2f}")
                print(f"Best Fitness: {results.best_fitnesses[trial].min():,.2f}") 
                print(f"Final Iteration Mean Fitness: {results.mean_fitnesses[trial, -1]:,.2f}\n")
            
            
            
        
        results.calculate_summary()
        if terminal_logs:
            print(f"Experiment {self.name} Complete.")
            results.print_macro_summary()
            results.print_trials_summary()
            
        return results
        
        

    
    def print(self) -> None:

        print(
            f"Starting Experiment: {self.name}\n"
            f"Evaporation rate: {self.evaporation_rate}\n"
            f"Number of ants: {self.n_ants}\n"
            f"Number of trials: {self.n_trials}\n"
            f"Maximum evaluations: {self.max_evaluations}"
        )
    

class ExperimentResults:
    
    def __init__(self, n_trials: int, n_iterations: int):
        
        self.execution_times = np.empty(n_trials, dtype=np.float64)
        self.best_fitnesses = np.empty((n_trials, n_iterations), dtype=np.float64)
        self.mean_fitnesses = np.empty((n_trials, n_iterations), dtype=np.float64)
        
    @classmethod
    def load(cls, filename: str) -> ExperimentResults:
        with np.load(file=filename, allow_pickle=False) as data:
            
            results = cls(n_trials=int(data["n_trials"]), n_iterations=int(data["n_iterations"]))
            results.execution_times = data["execution_times"]
            results.best_fitnesses = data["best_fitnesses"]
            results.mean_fitnesses = data["mean_fitnesses"]
            
            results.parameters = {
                "experiment_name": str(data["exp_name"]),
                "evaporation_rate": float(data["evaporation_rate"]),
                "n_ants": int(data["n_ants"]),
                "n_trials": int(data["n_trials"]),
                "max_evaluations": int(data["max_evaluations"])
            }
        results.calculate_summary()
        return results
            

    def save(self, experiment: Experiment, filename:str) -> None:

        np.savez_compressed(
            filename,
            
            execution_times = self.execution_times,
            best_fitnesses = self.best_fitnesses,
            mean_fitnesses = self.mean_fitnesses, 
            
            exp_name = experiment.name,
            evaporation_rate=experiment.evaporation_rate,
            n_ants=experiment.n_ants,
            n_trials=experiment.n_trials,
            max_evaluations=experiment.max_evaluations,
            
      
            n_iterations= experiment.max_evaluations // experiment.n_ants
        )
    
    
        
    def calculate_summary(self):

   

        start_mean = self.mean_fitnesses[:, 0]
        end_mean = self.mean_fitnesses[:, -1]
        mean_improvement = (start_mean - end_mean) / start_mean * 100
        
        start_min = self.best_fitnesses[:,0]
        best_min = self.best_fitnesses.min(axis=1)
        
        self.trials_summary = {
            "Execution Time (s)": self.execution_times,
            "Overall Best Fitness" : best_min,
            "First Iteration Best Fitness" : start_min,
            "Improvement in Best Fitness (%)" : (start_min - best_min) / start_min * 100,
            "Final Iteration Mean Fitness" : end_mean,
            "First Iteration Mean Fitness" : start_mean,
            "Improvement in Mean Fitness (%)" : mean_improvement
        }
        
        self.macro_summary = {
            "Best Fitness" : best_min.min(),
            "BF Trial" : best_min.argmin() + 1,
            "Mean BF" : best_min.mean(),
            "Std BF" : best_min.std(),
            "Average Improvement" : mean_improvement.mean(),
            "Total Time" : self.execution_times.sum(),
            "Average Time" : self.execution_times.mean()
            
        }
        
        

        
        
    def print_macro_summary(self) -> None:
        print(
            "Macro Results accross all trials: \n"
            f"Overall Best Fitness: {self.macro_summary["Best Fitness"]:,.2f} acheived on Trial: {self.macro_summary["BF Trial"]}\n"
            f"Mean best fitness: {self.macro_summary["Mean BF"]:,.2f}\n"
            f"Best fitness standard deviation: {self.macro_summary["Std BF"]:,.2f}\n"
            f"Average Improvement in Mean Fitness from First to Last Iteration {self.macro_summary["Average Improvement"]:,.2f}%\n"
            f"Total execution time: {self.macro_summary["Total Time"]:,.2f} seconds\n"
            f"Average execution time: {self.macro_summary["Average Time"]:,.2f} seconds"
        )
    def print_trials_summary(self) -> None:
        print("Results by trial: ")
        print(tabulate(self.trials_summary, headers="keys", showindex=range(1, len(self.execution_times) + 1), floatfmt=".2f"))
    

            
        
    
    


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
    experiments = [
        Experiment("Exp1", 0.05, 50, 5, 10000),
        Experiment("Exp2", 0.30, 50, 5, 10000),
        Experiment("Exp3", 0.05, 10, 5, 10000),
        Experiment("Exp4", 0.30, 10, 5, 10000)
    ]

    problem1 = Problem(1)
    problem2 = Problem(2)

    problem1.run(experiments, terminal_logs=True)
    problem2.run(experiments, terminal_logs=True)


