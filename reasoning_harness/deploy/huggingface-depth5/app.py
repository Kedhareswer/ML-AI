# Entry point for the free Gradio-SDK Space: Spaces run `python app.py` and route
# traffic to port 7860, so this starts the engine's own board page there.
try:  # ZeroGPU (the only free Gradio hardware) refuses to start without one
    import spaces

    @spaces.GPU
    def _unused():
        pass

    # spaces normally reports this from gr.Blocks.launch, which this app never calls
    from spaces.zero import client
    client.startup_report()
except ImportError:
    pass

from chess_nnue.ui import main

main(["--host", "0.0.0.0", "--port", "7860", "--weights", "artifacts/chess_nnue/chess.nnue"])
