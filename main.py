from experiment.RQ1 import run_rq1
from experiment.RQ2 import run_noise_experiment, run_feature_removal_experiment
from experiment.RQ3 import run_rq3

def main():
    print("Starting RQ1...")
    results = run_rq1()
    with open("rq1_results.txt", "w") as file:
        file.write("RQ1 Results\n")
        file.write("=" * 80 + "\n")
        file.write(results.to_string(index=False))
    print("\nRQ1 completed")

    
    print("\nStarting RQ2: Random Noise")
    noise_results = run_noise_experiment()
    with open("rq2_noise_results.txt", "w") as file:
        file.write("RQ2 Feature Removal Results\n")
        file.write("=" * 80 + "\n")
        file.write(noise_results.to_string(index=False))
    print("\nRandom noise experiment completed.")

    print("\nStarting RQ2: Feature Removal")
    removal_results = run_feature_removal_experiment()
    with open("rq2_feature_removal_results.txt", "w") as file:
        file.write("RQ2 Feature Removal Results\n")
        file.write("=" * 80 + "\n")
        file.write(removal_results.to_string(index=False))
    print("\nFeature removal experiment completed.")


    print("\nStarting RQ3: Feature Rotation")

    rotation_results = run_rq3()

    with open("rq3_feature_rotation_results.txt", "w") as file:
        file.write("RQ3 Feature Rotation Results\n")
        file.write("=" * 80 + "\n\n")

        file.write("Individual Rotation Results\n")
        file.write("-" * 80 + "\n")
        file.write(rotation_results.to_string(index=False))

        rotated = rotation_results[rotation_results["Condition"] == "Rotated"]

        summary = rotated.groupby("Model").agg(
            Mean_PR_AUC=("Test PR-AUC", "mean"),
            Std_PR_AUC=("Test PR-AUC", "std"),
            Mean_PR_AUC_Change=("PR-AUC Change", "mean"),
            Std_PR_AUC_Change=("PR-AUC Change", "std")
        )

        file.write("\n\nSummary Across Rotation Seeds\n")
        file.write("-" * 80 + "\n")
        file.write(summary.to_string())

    print("\nFeature rotation experiment completed.")


if __name__ == "__main__":
    main()
