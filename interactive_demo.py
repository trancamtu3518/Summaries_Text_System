#!/usr/bin/env python3
"""
Interactive script for T5 Text Summarization
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL_NAME = "minhtoan/t5-finetune-cnndaily-news"

def load_model():
    """Load model and tokenizer"""
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    print("✅ Model loaded!\n")
    return model, tokenizer

def summarize(text, model, tokenizer, max_length=150, min_length=30):
    """Summarize text"""
    inputs = tokenizer.encode(text, return_tensors="pt", max_length=1024, truncation=True)
    
    with torch.no_grad():
        summary_ids = model.generate(
            inputs,
            num_beams=4,
            max_length=max_length,
            min_length=min_length,
            early_stopping=True
        )
    
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

def main():
    """Interactive mode"""
    model, tokenizer = load_model()
    
    print("=" * 70)
    print("T5 Text Summarization (CNN/Daily News)")
    print("=" * 70)
    print("Enter your text to summarize. Type 'quit' to exit.")
    print("Type 'exit' to end.")
    print("=" * 70)
    
    while True:
        print("\n📝 Enter text (or 'quit' to exit):")
        print("-" * 70)
        
        text = []
        while True:
            line = input()
            if line.lower() == 'quit':
                print("\n👋 Goodbye!")
                return
            if line.lower() == 'done':
                break
            text.append(line)
        
        if not text:
            continue
        
        full_text = "\n".join(text)
        print("\n⏳ Summarizing...")
        
        summary = summarize(full_text, model, tokenizer)
        
        print("\n📋 Summary:")
        print("-" * 70)
        print(summary)
        print("-" * 70)

if __name__ == "__main__":
    main()
