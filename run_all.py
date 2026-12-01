
import sys
import time

def run_step(step_name, module_name):
    print(f"\n{'█' * 60}")
    print(f"█  {step_name}")
    print(f"{'█' * 60}\n")
    start = time.time()

    try:
        from importlib import import_module
        mod = import_module(module_name)
        result = mod.main()
        if isinstance(result, int) and result != 0:
            raise RuntimeError(f"step exited with code {result}")
        elapsed = time.time() - start
        print(f"\n  {step_name} completed in {elapsed/60:.1f} minutes")
        return True
    except Exception as e:
        print(f"\n {step_name} FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    skip_data = "--skip-data" in sys.argv

    steps = []
    if not skip_data:
        steps.append(("Step 0: Environment Check", "00_setup"))
        steps.append(("Step 1: Data Preparation", "01_data_preparation"))
    steps.append(("Step 2: Knowledge Base", "02_knowledge_base"))
    steps.append(("Step 3: RAG Pipeline Test", "03_rag_pipeline"))

    print("=" * 60)
    print(" EmpathyRAG — Full Pipeline Runner")
    print("=" * 60)
    print(f"\nSteps to run: {len(steps)}")
    if skip_data:
        print("  (Skipping data preparation — using existing data)")

    total_start = time.time()

    for step_name, module_name in steps:
        success = run_step(step_name, module_name)
        if not success:
            print(f"\n Pipeline stopped at: {step_name}")
            print("Fix the error and re-run.")
            sys.exit(1)

    total_elapsed = time.time() - total_start

    print(f"\n{'=' * 60}")
    print(" FULL PIPELINE COMPLETE!")
    print(f"   Total time: {total_elapsed/60:.1f} minutes")
    print(f"{'=' * 60}")
    print("\nNext steps:")
    print("  python 04_evaluation.py    # Run evaluation experiments")
    print("  python 05_web_demo.py      # Launch Gradio web UI")

if __name__ == "__main__":
    main()
