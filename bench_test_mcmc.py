import pandas as pd
import numpy as np
import random
import collections
import sys
import os

class MCMCPhysicsBench:
    def __init__(self, history_path='history.csv'):
        self.history = pd.read_csv(history_path)
        self.valid_range = list(range(1, 60))
        
    def get_heat_map(self):
        """
        Calculate global frequency including Bonus Ball.
        """
        cols = [c for c in ['N1','N2','N3','N4','N5','N6','Bonus'] if c in self.history.columns]
        all_numbers = self.history[cols].values.flatten()
        all_numbers = [int(n) for n in all_numbers if pd.notna(n) and n > 0]
        return collections.Counter(all_numbers)

    def get_locked_numbers(self):
        """
        Iron Rule: >= 3 hits in last 10 draws (Main Draws Only).
        """
        last_10 = self.history.tail(10)
        # Main draws only for structure locking
        cols = [c for c in ['N1','N2','N3','N4','N5','N6'] if c in self.history.columns]
        recent_numbers = last_10[cols].values.flatten()
        recent_numbers = [int(n) for n in recent_numbers if pd.notna(n) and n > 0]
        
        counts = collections.Counter(recent_numbers)
        return {num for num, count in counts.items() if count >= 3}

    def run_benchmark(self):
        print("--- MCMC PHYSICS BENCHMARK START ---")
        
        # 1. Locks
        locked = self.get_locked_numbers()
        print(f"🔒 Locked Anchors (Threshold >= 3): {sorted(list(locked))}")
        
        # 2. Heat Map
        heat_map = self.get_heat_map()
        print(f"🔥 Heat Map Loaded (Total Data Points: {sum(heat_map.values())})")
        
        # 3. The Walker
        STEPS = 20000
        BURN_IN = 2000
        
        current_ticket = list(locked)
        remaining_slots = 6 - len(current_ticket)
        
        available = [n for n in self.valid_range if n not in locked]
        if remaining_slots > 0:
            current_ticket.extend(random.sample(available, remaining_slots))
        elif remaining_slots < 0:
            current_ticket = current_ticket[:6]
            
        current_ticket = sorted(current_ticket)
        
        def get_total_heat(ticket):
            return sum(heat_map[n] for n in ticket)
            
        current_heat = get_total_heat(current_ticket)
        
        # Tracking
        max_heat = current_heat
        best_ticket = list(current_ticket)
        
        # Frequency Counter for candidates (post burn-in)
        candidate_freq = collections.Counter()
        
        print(f"🚶 Walker Start. Steps: {STEPS}. Burn-In: {BURN_IN}.")
        
        for step in range(STEPS):
            proposal = list(current_ticket)
            swappable_indices = [i for i, n in enumerate(proposal) if n not in locked]
            
            if not swappable_indices:
                break
                
            idx_to_swap = random.choice(swappable_indices)
            
            valid_new = [n for n in self.valid_range if n not in proposal]
            if not valid_new: break
            new_val = random.choice(valid_new)
            
            proposal[idx_to_swap] = new_val
            proposal_heat = get_total_heat(proposal)
            
            if proposal_heat > current_heat:
                current_ticket = proposal
                current_heat = proposal_heat
            else:
                if current_heat > 0:
                    alpha = proposal_heat / current_heat
                    if random.random() < alpha:
                        current_ticket = proposal
                        current_heat = proposal_heat
            
            if step >= BURN_IN:
                # Track statistics
                if current_heat > max_heat:
                    max_heat = current_heat
                    best_ticket = list(current_ticket)
                
                # Count individual numbers in the visiting chain (excluding locked ones)
                # to seeing what the walker prefers
                for num in current_ticket:
                    if num not in locked:
                        candidate_freq[num] += 1
                        
        print("--- BENCHMARK RESULTS ---")
        print(f"🔥 Max Heat Found: {max_heat}")
        print(f"🎫 Best Ticket: {sorted(best_ticket)}")
        
        print("\n🏆 Top 12 Candidates (by Frequency in Chain):")
        top_12 = candidate_freq.most_common(12)
        for num, freq in top_12:
            print(f"   #{num}: {freq} hits")
            
        print("\n✅ Benchmark Complete.")

if __name__ == "__main__":
    bench = MCMCPhysicsBench()
    bench.run_benchmark()
