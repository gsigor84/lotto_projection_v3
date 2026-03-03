import pandas as pd
import random
import numpy as np
import copy
from arena import Arena
from models.logic_xgboost import LogicXGBoost

class GeneticOptimizer:
    def __init__(self, population_size=10, mutation_rate=0.2):
        self.pop_size = population_size
        self.mutation_rate = mutation_rate
        self.arena = Arena()
        self.generation = 0
        self.best_solution = None
        self.best_score = -float('inf')
        
    def create_individual(self):
        """Creates a random genome: [nuclear_boost, strict_penalty, recency_weight]"""
        return {
            'nuclear_boost': round(random.uniform(2.0, 6.0), 1),
            'strict_penalty': round(random.uniform(2.0, 5.0), 1),
            'recency_weight': round(random.uniform(1.0, 4.0), 1)
        }
        
    def fitness(self, genome):
        """Evaluates genome using the Arena (Backtest 2024-2025)."""
        # Define wrapper class for this genome
        boost = genome['nuclear_boost']
        penalty = genome['strict_penalty']
        recency = genome['recency_weight']
        
        class GenomedModel(LogicXGBoost):
            def __init__(self):
                super().__init__(
                    nuclear_boost=boost,
                    strict_penalty=penalty,
                    recency_weight=recency
                )
        
        try:
            # Shortened run for speed (1-year backtest)
            total, avg = self.arena.backtest(GenomedModel, start_year=2024, end_year=2025)
            # Fitness is Average Score
            return avg
        except Exception as e:
            print(f"Genome Crashed: {genome} | Error: {e}")
            return 0
            
    def crossover(self, parent1, parent2):
        """Uniform Crossover"""
        child = {}
        for key in parent1:
            child[key] = parent1[key] if random.random() > 0.5 else parent2[key]
        return child
        
    def mutate(self, genome):
        """Randomly alters genes based on mutation rate"""
        mutated = copy.deepcopy(genome)
        if random.random() < self.mutation_rate:
            # Mutate Boost
            mutated['nuclear_boost'] += random.choice([-0.5, 0.5, -1.0, 1.0])
            mutated['nuclear_boost'] = max(1.0, min(10.0, mutated['nuclear_boost']))
            
        if random.random() < self.mutation_rate:
            # Mutate Penalty
            mutated['strict_penalty'] += random.choice([-0.5, 0.5])
            mutated['strict_penalty'] = max(1.0, min(10.0, mutated['strict_penalty']))
            
        if random.random() < self.mutation_rate:
            # Mutate Recency
            mutated['recency_weight'] += random.choice([-0.1, 0.1, -0.5, 0.5])
            mutated['recency_weight'] = max(1.0, min(5.0, mutated['recency_weight']))
            
        return mutated
        
    def run_evolution(self, generations=5):
        print(f"🧬 STARTING GENETIC EVOLUTION (Pop: {self.pop_size}, Gens: {generations}) 🧬")
        
        # 1. Initialization
        population = [self.create_individual() for _ in range(self.pop_size)]
        
        for gen in range(generations):
            self.generation = gen + 1
            print(f"\n--- Generation {self.generation} ---")
            
            # 2. Evaluation
            scored_pop = []
            for i, individual in enumerate(population):
                score = self.fitness(individual)
                scored_pop.append((individual, score))
                print(f"Ind {i+1}: {individual} -> Score: {score:.4f}")
                
                # Global Best Tracking
                if score > self.best_score:
                    self.best_score = score
                    self.best_solution = individual
                    print(f"🏆 NEW CHAMPION: {score:.4f} 🏆")
            
            # 3. Selection (Top 50% survive)
            scored_pop.sort(key=lambda x: x[1], reverse=True)
            survivors = scored_pop[:self.pop_size // 2]
            parents = [p[0] for p in survivors]
            
            print(f"Top Score Gen {self.generation}: {survivors[0][1]:.4f}")
            
            # 4. Reproduction
            next_gen = []
            # Elitism: Keep the very best unchanged
            next_gen.append(survivors[0][0])
            
            while len(next_gen) < self.pop_size:
                p1 = random.choice(parents)
                p2 = random.choice(parents)
                child = self.crossover(p1, p2)
                child = self.mutate(child)
                next_gen.append(child)
                
            population = next_gen
            
        print("\n\n=== 🧬 EVOLUTION COMPLETE 🧬 ===")
        print(f"Best Score Achieved: {self.best_score:.4f}")
        print(f"Optimal Parameters: {self.best_solution}")

if __name__ == "__main__":
    # Small population for demo speed
    optimizer = GeneticOptimizer(population_size=4, mutation_rate=0.3)
    optimizer.run_evolution(generations=3)
