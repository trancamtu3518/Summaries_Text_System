#!/usr/bin/env python3
"""
Demo script for T5 Fine-tuned Model on CNN/Daily News
Downloads model from Hugging Face and performs text summarization
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Configuration
MODEL_NAME = "minhtoan/t5-finetune-cnndaily-news"
MAX_LENGTH = 150
MIN_LENGTH = 30

def download_and_load_model():
    """Download and load model and tokenizer from Hugging Face"""
    print(f"📥 Downloading model: {MODEL_NAME}")
    print("-" * 60)
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    
    print("✅ Model loaded successfully!")
    print(f"Model size: {model.num_parameters():,} parameters")
    print("-" * 60)
    
    return model, tokenizer

def summarize_text(text, model, tokenizer, max_length=MAX_LENGTH, min_length=MIN_LENGTH):
    """Summarize text using the T5 model"""
    # Prepare input
    inputs = tokenizer.encode(text, return_tensors="pt", max_length=1024, truncation=True)
    
    # Generate summary
    with torch.no_grad():
        summary_ids = model.generate(
            inputs,
            num_beams=4,
            max_length=max_length,
            min_length=min_length,
            early_stopping=True
        )
    
    # Decode summary
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

def main():
    """Main demo function"""
    # Load model
    model, tokenizer = download_and_load_model()
    
    # Sample texts for demonstration
    sample_texts = [
        """
        The United States has announced a new environmental initiative to combat climate change. 
        The program includes a $100 billion investment in renewable energy infrastructure and aims to reduce 
        carbon emissions by 50% over the next decade. The administration stated that this is a critical step 
        in addressing the climate crisis and creating green jobs across the country. Environmental groups have 
        praised the move, though some critics argue it doesn't go far enough.
        """,
        """
        A breakthrough in medical science has been achieved as researchers successfully developed a new treatment 
        for a previously incurable disease. The experimental therapy, which uses advanced genetic engineering techniques, 
        showed a 90% success rate in clinical trials involving 500 patients. Doctors believe this could revolutionize 
        treatment for millions of people worldwide. The treatment is expected to be available to the general public 
        within the next two years pending regulatory approval.
        """
    ]
    
    # Perform summarization
    print("\n📝 Summarization Demo")
    print("=" * 60)
    
    for i, text in enumerate(sample_texts, 1):
        print(f"\n📄 Example {i}:")
        print(f"Original text:\n{text.strip()}\n")
        
        summary = summarize_text(text, model, tokenizer)
        
        print(f"Summary:\n{summary}\n")
        print("-" * 60)
    
    print("\n✅ Demo completed successfully!")

if __name__ == "__main__":
    main()
