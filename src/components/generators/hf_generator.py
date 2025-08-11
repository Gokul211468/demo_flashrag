from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from ..base import BaseGenerator, Document
from typing import List

class HuggingFaceGenerator(BaseGenerator):
    """Generator using HuggingFace models"""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-medium"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        
        # Set pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def generate(self, query: str, context: List[Document]) -> str:
        """Generate answer using retrieved context"""
        # Format context
        context_text = "\n".join([f"Document {i+1}: {doc.content}" 
                                 for i, doc in enumerate(context)])
        
        # Create prompt
        prompt = f"""Context:
{context_text}

Question: {query}
Answer:"""
        
        # Tokenize and generate
        inputs = self.tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=150,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the generated part
        answer = response[len(prompt):].strip()
        return answer