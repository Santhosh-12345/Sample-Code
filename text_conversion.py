"""
Time-Series to Text Conversion using BioBART
Converts preprocessed vital signs to textual summaries
"""
import torch
from transformers import BartForConditionalGeneration, BartTokenizer
import config
from typing import Optional


class VitalToTextConverter:
    """
    Converts vital sign time series to text using BioBART
    """
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize BioBART model and tokenizer
        
        Args:
            model_name: HuggingFace model name (defaults to config)
        """
        self.model_name = model_name or config.MODEL_CONFIG['biobart_model']
        print(f"Loading BioBART model: {self.model_name}")
        
        try:
            self.tokenizer = BartTokenizer.from_pretrained(self.model_name)
            self.model = BartForConditionalGeneration.from_pretrained(self.model_name)
            self.device = torch.device(config.TRAIN_CONFIG['device'])
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"Warning: Could not load {self.model_name}. Using fallback.")
            print(f"Error: {e}")
            # Fallback to standard BART
            self.model_name = "facebook/bart-base"
            self.tokenizer = BartTokenizer.from_pretrained(self.model_name)
            self.model = BartForConditionalGeneration.from_pretrained(self.model_name)
            self.device = torch.device(config.TRAIN_CONFIG['device'])
            self.model.to(self.device)
            self.model.eval()
    
    def convert_to_text(self, vital_text: str, max_length: int = 512) -> str:
        """
        Convert vital signs text to a more natural language summary
        
        Args:
            vital_text: Formatted vital signs text (from format_vitals_as_text)
            max_length: Maximum length of generated text
        
        Returns:
            Natural language summary of vital signs
        """
        if not vital_text or vital_text.strip() == "":
            return "No vital signs recorded."
        
        # Prepare input
        input_text = f"Summarize the following patient vital signs: {vital_text}"
        
        # Tokenize
        inputs = self.tokenizer(
            input_text,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate summary
        with torch.no_grad():
            try:
                outputs = self.model.generate(
                    inputs['input_ids'],
                    max_length=max_length,
                    num_beams=4,
                    early_stopping=True,
                    do_sample=False
                )
                
                # Decode
                summary = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                return summary
            except Exception as e:
                print(f"Error in text generation: {e}")
                # Return original text if generation fails
                return vital_text
    
    def batch_convert(self, vital_texts: list, max_length: int = 512) -> list:
        """
        Convert multiple vital sign texts in batch
        
        Args:
            vital_texts: List of formatted vital signs texts
            max_length: Maximum length of generated text
        
        Returns:
            List of natural language summaries
        """
        summaries = []
        for vital_text in vital_texts:
            summary = self.convert_to_text(vital_text, max_length)
            summaries.append(summary)
        return summaries


def convert_vitals_to_text_simple(vital_text: str) -> str:
    """
    Simple conversion without BioBART (fallback)
    Converts structured vital text to more natural language
    """
    if not vital_text or vital_text == "No vital signs available.":
        return "No vital signs available for this patient."
    
    # Simple template-based conversion
    parts = vital_text.split(" | ")
    summary_parts = []
    
    for part in parts:
        if ":" in part:
            vital_name, values = part.split(":", 1)
            values_list = [v.strip() for v in values.split(",")]
            num_values = len(values_list)
            
            if num_values > 0:
                avg_value = sum([float(v) for v in values_list if v.replace('.', '').replace('-', '').isdigit()]) / num_values
                summary_parts.append(
                    f"The patient's {vital_name.lower()} averaged {avg_value:.2f} over the monitoring period, "
                    f"with {num_values} recorded measurements."
                )
    
    if summary_parts:
        return " ".join(summary_parts)
    else:
        return vital_text

