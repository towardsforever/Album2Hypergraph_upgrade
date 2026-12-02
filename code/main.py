import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    print("=" * 60)
    print("Album2Hypergraph v2.0 - Multi-Agent Pipeline")
    print("=" * 60)
    
    from experiments import experiment_b_voting
    
    print("\n[1/2] Running voting strategy comparison...")
    experiment_b_voting.run(
        "data/PIPA/ml_edges_results_pipa.jsonl",
        "data/PIPA/new_pairwise_face_train_labels.txt"
    )
    
    from experiments import experiment_c_algorithm
    print("\n[2/2] Running Multi-Agent algorithm pipeline...")
    experiment_c_algorithm.run()

if __name__ == "__main__":
    main()
