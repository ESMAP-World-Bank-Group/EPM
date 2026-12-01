"""Run the full MDV representative-day workflow (steps 1-3)."""
import step1_prepare_input
import step2_run_poncelet
import step3_build_epm_inputs

if __name__ == "__main__":
    step1_prepare_input.main()
    step2_run_poncelet.main()
    step3_build_epm_inputs.main()
