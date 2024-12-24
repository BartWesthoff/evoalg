import numpy as np

class GeneticAlgorithm:
    def __init__(self, problem, pop_size, mutation_rate, crossover_rate, tournament_size, run_budget):
        self.problem = problem
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.tournament_size = tournament_size
        self.run_budget = run_budget
        self.dimension = problem.meta_data.n_variables
        self.population = np.random.randint(0, 2, size=(pop_size, self.dimension))
        self.pop_f = np.array([self.problem(ind) for ind in self.population])
        self.f_opt = -np.inf
        self.num_evals = len(self.pop_f)

    def mating_selection(self):
        selected = np.zeros_like(self.population)
        for i in range(self.pop_size):
            indices = np.random.choice(self.pop_size, self.tournament_size, replace=False)
            best_idx = indices[np.argmax(self.pop_f[indices])]
            selected[i] = self.population[best_idx]
        return selected

    def uniform_crossover(self, p1, p2):
        mask = np.random.rand(self.dimension) < 0.5
        offspring1 = np.where(mask, p1, p2)
        offspring2 = np.where(mask, p2, p1)
        return offspring1, offspring2

    def mutation(self, population):
        mutation_mask = np.random.rand(*population.shape) < self.mutation_rate
        population ^= mutation_mask  # Apply mutation using bitwise XOR
        return population

    def run(self):
        while self.num_evals < self.run_budget:
            best_parents = self.mating_selection()
            offspring = np.empty_like(self.population)

            for i in range(0, self.pop_size, 2):
                if i + 1 < self.pop_size and np.random.rand() < self.crossover_rate:
                    offspring[i], offspring[i + 1] = self.uniform_crossover(
                        best_parents[i], best_parents[i + 1]
                    )
                else:
                    offspring[i] = best_parents[i]
                    if i + 1 < self.pop_size:
                        offspring[i + 1] = best_parents[i + 1]

            offspring = self.mutation(offspring)

            offspring_f = np.array([self.problem(ind) for ind in offspring])
            self.f_opt = max(self.f_opt, offspring_f.max())
            self.num_evals += len(offspring_f)

            self.population = offspring
            self.pop_f = offspring_f

        return self.f_opt