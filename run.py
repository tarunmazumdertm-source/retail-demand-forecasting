"""Run Retail Demand Forecasting on synthetic data."""
import argparse
import json
from common import json_ready
from demand_forecasting import run

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm",action="store_true",help="Use configured local model where supported")
    args = parser.parse_args()
    if args.llm and not False: parser.error("This project does not use a language model.")
    print(json.dumps(json_ready(run(use_llm=args.llm)),indent=2,ensure_ascii=False,allow_nan=False))

if __name__ == "__main__": main()
