import argparse
from transformers import pipeline

def read_file(filepath):
    try:
        with open(filepath, "r") as file:
            return file.read()
    except FileNotFoundError:
        print(f"No file found at {filepath}")
        exit(1)

def summarize_text(text):
    summarizer=pipeline("summarization",model="facebook/bart-large-cnn")
    summary = summarizer(text, max_length=100, min_length=30, do_sample=False)
    return summary[0]["summary_text"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize a text file using Hugging Face Transformers.")
    parser.add_argument("filepath", help="Path to the .txt file")
    args = parser.parse_args()
    
    text = read_file(args.filepath)
    result = summarize_text(text)
    print("Summary: \n", result)