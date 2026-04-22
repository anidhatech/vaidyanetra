"""
Prediction CLI for the VaidyaNetra NER pipeline.

Runs a trained NER model on raw text input (from a file, stdin, or
a direct ``--text`` argument) and outputs detected PII/PHI entities
in JSON or human-readable format.

Usage::

    # Predict from a text file
    python -m vaidyanetra.ml.scripts.predict \\
        --checkpoint outputs/clinicalbert-ner-v1/best-model \\
        --input-file patient_notes.txt

    # Predict from a direct string
    python -m vaidyanetra.ml.scripts.predict \\
        --checkpoint outputs/clinicalbert-ner-v1/best-model \\
        --text "Patient Rajesh Kumar, Aadhaar 2345 6789 0123"

    # Predict from stdin
    echo "Dr. Anita Sharma prescribed Metformin" | \\
        python -m vaidyanetra.ml.scripts.predict \\
            --checkpoint outputs/clinicalbert-ner-v1/best-model \\
            --stdin

    # Output as JSON
    python -m vaidyanetra.ml.scripts.predict \\
        --checkpoint outputs/clinicalbert-ner-v1/best-model \\
        --input-file notes.txt --format json --output results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("vaidyanetra.ml.predict")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """
    Parse command-line arguments for the prediction script.

    Args:
        argv: Argument list.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Run PII/PHI NER prediction on raw text.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained model checkpoint directory.",
    )

    # Input source (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--text",
        type=str,
        help="Direct text string to analyse.",
    )
    input_group.add_argument(
        "--input-file",
        type=str,
        help="Path to a text file to analyse.",
    )
    input_group.add_argument(
        "--stdin",
        action="store_true",
        default=False,
        help="Read input text from stdin.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write output file (default: stdout).",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["json", "table", "jsonl"],
        default="table",
        help="Output format: 'json', 'jsonl', or 'table' (default: table).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device (e.g. 'cpu', 'cuda:0'). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="Minimum confidence threshold for entity output (0.0-1.0).",
    )
    return parser.parse_args(argv)


def _format_table(results: list[dict]) -> str:
    """
    Format prediction results as a human-readable table.

    Args:
        results: List of result dictionaries.

    Returns:
        Formatted table string.
    """
    lines: list[str] = []

    for result in results:
        text = result["text"]
        entities = result["entities"]

        lines.append("=" * 72)
        if len(text) > 200:
            lines.append(f"Text: {text[:200]}...")
        else:
            lines.append(f"Text: {text}")
        lines.append("-" * 72)

        if not entities:
            lines.append("  No entities detected.")
        else:
            lines.append(
                f"  {'Type':<20} {'Text':<30} {'Conf':>6}  "
                f"{'Start':>5} {'End':>5}"
            )
            lines.append(f"  {'─' * 20} {'─' * 30} {'─' * 6}  {'─' * 5} {'─' * 5}")
            for ent in entities:
                ent_text = ent["text"]
                if len(ent_text) > 28:
                    ent_text = ent_text[:25] + "..."
                lines.append(
                    f"  {ent['entity_type']:<20} {ent_text:<30} "
                    f"{ent['confidence']:>5.2f}  "
                    f"{ent['start_char']:>5d} {ent['end_char']:>5d}"
                )

        lines.append(f"  Total entities: {len(entities)}")
        lines.append("")

    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    """
    Run NER prediction on the provided input.

    Args:
        argv: Optional argument list for testing.

    Returns:
        Exit code: 0 on success, 1 on failure.
    """
    args = parse_args(argv)

    try:
        from vaidyanetra.ml.ner_pipeline.inference import NERInferenceEngine
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.exists():
            logger.error("Checkpoint not found: %s", checkpoint_path)
            return 1

        # Load input text
        if args.text:
            input_texts = [args.text]
        elif args.input_file:
            input_path = Path(args.input_file)
            if not input_path.exists():
                logger.error("Input file not found: %s", input_path)
                return 1
            raw = input_path.read_text(encoding="utf-8")
            # Split on double newlines for multi-document files
            paragraphs = [p.strip() for p in raw.split("\n\n") if p.strip()]
            input_texts = paragraphs if paragraphs else [raw]
        elif args.stdin:
            raw = sys.stdin.read()
            if not raw.strip():
                logger.error("No input received from stdin.")
                return 1
            input_texts = [raw.strip()]
        else:
            logger.error("No input source specified.")
            return 1

        # Load inference engine
        logger.info("Loading model from %s", checkpoint_path)
        schema = LabelSchema()
        engine = NERInferenceEngine.from_checkpoint(
            checkpoint_path,
            schema=schema,
            device=args.device,
            batch_size=args.batch_size,
        )

        # Run prediction
        logger.info("Running prediction on %d text(s)...", len(input_texts))
        results = engine.predict_batch(input_texts)

        # Filter by confidence threshold
        serialised: list[dict] = []
        for result in results:
            entities = [
                {
                    "entity_type": e.entity_type,
                    "text": e.text,
                    "start_char": e.start_char,
                    "end_char": e.end_char,
                    "confidence": e.confidence,
                    "label_sequence": e.label_sequence,
                }
                for e in result.entities
                if e.confidence >= args.min_confidence
            ]
            serialised.append({
                "text": result.text,
                "entities": entities,
                "num_entities": len(entities),
            })

        # Format output
        if args.format == "json":
            output_str = json.dumps(serialised, indent=2, ensure_ascii=False)
        elif args.format == "jsonl":
            output_str = "\n".join(
                json.dumps(r, ensure_ascii=False) for r in serialised
            )
        else:
            output_str = _format_table(serialised)

        # Write output
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(output_str + "\n", encoding="utf-8")
            logger.info("Results written to %s", output_path)
        else:
            print(output_str)

        total_entities = sum(r["num_entities"] for r in serialised)
        logger.info(
            "Prediction complete: %d text(s), %d entities detected.",
            len(serialised), total_entities,
        )

        return 0

    except Exception:
        logger.exception("Prediction failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
