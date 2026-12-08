"""Command line: answer a question about a video with VLoop.

    vloop --model jbistanbul/VLoop-7B --video clip.mp4 \
        --question "What does the person do after opening the fridge?" \
        --options "Takes out milk" "Closes it" "Leaves the room" "Turns on the light"
"""
import argparse
import json


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vloop", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face repo id or local folder")
    ap.add_argument("--video", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--options", nargs="+", required=True, help="answer options, with or without 'A.' labels")
    ap.add_argument("--loops", default="adaptive", help="'adaptive' (default), 'all', or a fixed count 0, 1 or 2")
    ap.add_argument("--frames", type=int, default=None, help="number of frames (default: the model's, 16)")
    ap.add_argument("--start", type=float, default=None, help="clip start in seconds")
    ap.add_argument("--end", type=float, default=None, help="clip end in seconds")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    from .pipeline import VLoopPipeline

    loops = args.loops if args.loops in ("adaptive", "all") else int(args.loops)
    pipe = VLoopPipeline.from_pretrained(args.model, device=args.device)
    result = pipe(args.video, args.question, args.options, loops=loops, num_frames=args.frames,
                  start=args.start, end=args.end)
    result.pop("token_ids", None)
    for out in result.get("per_loop", {}).values():
        out.pop("token_ids", None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
