"""
Custom miniLM Architecture for Resume Information Extraction
Transformer-based model specifically designed for resume understanding with unsupervised learning components
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModel, 
    AutoConfig,
    TrainingArguments,
    Trainer,
    BertTokenizer,
    BertModel
)
from transformers.modeling_outputs import BaseModelOutput
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from pathlib import Path
import json

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ResumeEmbeddingLayer(nn.Module):
    """
    Custom embedding layer for resume-specific tokens and entities
    """
    def __init__(self, vocab_size: int, hidden_size: int, max_position_embeddings: int = 512):
        super().__init__()
        self.token_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        
        # Resume-specific entity type embeddings
        self.entity_type_embeddings = nn.Embedding(20, hidden_size)  # 20 different entity types
        
        # Section type embeddings (experience, education, skills, etc.)
        self.section_embeddings = nn.Embedding(10, hidden_size)
        
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor = None,
                entity_type_ids: torch.Tensor = None, section_ids: torch.Tensor = None):
        """
        Forward pass for custom embeddings
        """
        seq_length = input_ids.size(1)
        
        if position_ids is None:
            position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        
        # Get embeddings
        token_embeddings = self.token_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        
        # Add embeddings
        embeddings = token_embeddings + position_embeddings
        
        # Add entity type embeddings if provided
        if entity_type_ids is not None:
            entity_embeddings = self.entity_type_embeddings(entity_type_ids)
            embeddings += entity_embeddings
        
        # Add section embeddings if provided
        if section_ids is not None:
            section_embeddings = self.section_embeddings(section_ids)
            embeddings += section_embeddings
        
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings

class MultiHeadSelfAttention(nn.Module):
    """
    Custom multi-head self-attention for resume understanding
    """
    def __init__(self, hidden_size: int, num_attention_heads: int = 12, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = num_attention_heads * self.attention_head_size
        
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
    
    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(new_x_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        
        # Calculate attention scores
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / torch.sqrt(torch.tensor(self.attention_head_size, dtype=torch.float32))
        
        if attention_mask is not None:
            attention_scores += attention_mask
        
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_context_layer_shape)
        
        # Apply output projection
        attention_output = self.dense(context_layer)
        attention_output = self.dropout(attention_output)
        attention_output = self.layer_norm(attention_output + hidden_states)
        
        return attention_output

class ResumeTransformerBlock(nn.Module):
    """
    Custom transformer block optimized for resume processing
    """
    def __init__(self, hidden_size: int, num_attention_heads: int = 12, 
                 intermediate_size: int = 3072, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadSelfAttention(hidden_size, num_attention_heads, dropout)
        
        # Feed-forward network
        self.intermediate = nn.Linear(hidden_size, intermediate_size)
        self.output = nn.Linear(intermediate_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        # Self-attention
        attention_output = self.attention(hidden_states, attention_mask)
        
        # Feed-forward
        intermediate_output = self.intermediate(attention_output)
        intermediate_output = F.gelu(intermediate_output)
        
        layer_output = self.output(intermediate_output)
        layer_output = self.dropout(layer_output)
        layer_output = self.layer_norm(layer_output + attention_output)
        
        return layer_output

class ResumeMiniLM(nn.Module):
    """
    Custom miniLM architecture for resume information extraction
    Combines transformer blocks with task-specific heads
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        
        # Model dimensions
        self.hidden_size = config.get('hidden_size', 768)
        self.num_hidden_layers = config.get('num_hidden_layers', 6)
        self.num_attention_heads = config.get('num_attention_heads', 12)
        self.intermediate_size = config.get('intermediate_size', 3072)
        self.vocab_size = config.get('vocab_size', 30522)
        self.max_position_embeddings = config.get('max_position_embeddings', 512)
        
        # Embedding layer
        self.embeddings = ResumeEmbeddingLayer(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            max_position_embeddings=self.max_position_embeddings
        )
        
        # Transformer blocks
        self.encoder = nn.ModuleList([
            ResumeTransformerBlock(
                hidden_size=self.hidden_size,
                num_attention_heads=self.num_attention_heads,
                intermediate_size=self.intermediate_size
            ) for _ in range(self.num_hidden_layers)
        ])
        
        # Pooling layer
        self.pooler = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh()
        )
        
        # Task-specific heads
        self.entity_classifier = nn.Linear(self.hidden_size, 50)  # 50 different entity types
        self.section_classifier = nn.Linear(self.hidden_size, 10)  # 10 section types
        
        # Unsupervised learning heads
        self.contrastive_projection = nn.Linear(self.hidden_size, 256)
        self.clustering_projection = nn.Linear(self.hidden_size, 128)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                entity_type_ids: Optional[torch.Tensor] = None, section_ids: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None, return_dict: bool = True, **kwargs) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the model
        Note: token_type_ids is ignored for compatibility with BERT tokenizer
        """
        batch_size, seq_length = input_ids.shape
        
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length), device=input_ids.device)
        
        # Convert attention mask to attention bias
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=torch.float32)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        
        # Get embeddings
        embedding_output = self.embeddings(
            input_ids=input_ids,
            entity_type_ids=entity_type_ids,
            section_ids=section_ids
        )
        
        # Pass through transformer blocks
        hidden_states = embedding_output
        for layer in self.encoder:
            hidden_states = layer(hidden_states, extended_attention_mask)
        
        # Get sequence output and pooled output
        sequence_output = hidden_states
        pooled_output = self.pooler(sequence_output[:, 0])  # Use [CLS] token
        
        # Task-specific predictions
        entity_logits = self.entity_classifier(sequence_output)
        section_logits = self.section_classifier(pooled_output)
        
        # Unsupervised learning features
        contrastive_features = self.contrastive_projection(pooled_output)
        clustering_features = self.clustering_projection(pooled_output)
        
        outputs = {
            'last_hidden_state': sequence_output,
            'pooler_output': pooled_output,
            'entity_logits': entity_logits,
            'section_logits': section_logits,
            'contrastive_features': contrastive_features,
            'clustering_features': clustering_features
        }
        
        return outputs
    
    def get_embeddings(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get document embeddings for similarity search
        """
        outputs = self.forward(input_ids, attention_mask)
        return outputs['pooler_output']

class ResumeDataset(Dataset):
    """
    Dataset class for resume training data
    """
    def __init__(self, texts: List[str], tokenizer, max_length: int = 512,
                 entity_labels: Optional[List[List[int]]] = None, section_labels: Optional[List[int]] = None):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.entity_labels = entity_labels
        self.section_labels = section_labels
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze()
        }
        
        # Add labels if available
        if self.entity_labels is not None:
            # Pad or truncate entity labels to match sequence length
            entity_label = self.entity_labels[idx][:self.max_length]
            entity_label += [0] * (self.max_length - len(entity_label))
            item['entity_labels'] = torch.tensor(entity_label, dtype=torch.long)
        
        if self.section_labels is not None:
            item['section_labels'] = torch.tensor(self.section_labels[idx], dtype=torch.long)
        
        return item

class UnsupervisedLoss(nn.Module):
    """
    Unsupervised loss functions for contrastive learning and clustering
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.cosine_similarity = nn.CosineSimilarity(dim=-1)
    
    def contrastive_loss(self, features: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Contrastive loss for learning similar resume representations
        """
        batch_size = features.shape[0]
        
        # Normalize features
        features = F.normalize(features, dim=-1)
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        
        # Create labels for positive pairs
        if labels is None:
            # For self-supervised learning, positive pairs are augmented versions
            labels = torch.arange(batch_size, device=features.device)
        
        # Compute loss
        logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
        logits = similarity_matrix - logits_max.detach()
        
        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        
        # Compute mean log-likelihood for positive pairs
        mask = torch.eq(labels.unsqueeze(0), labels.unsqueeze(1)).float()
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        
        loss = -mean_log_prob_pos.mean()
        return loss
    
    def clustering_loss(self, features: torch.Tensor, cluster_centers: torch.Tensor) -> torch.Tensor:
        """
        Clustering loss for unsupervised grouping of similar resumes
        """
        # Compute distances to cluster centers
        distances = torch.cdist(features, cluster_centers, p=2)
        
        # Soft assignment
        assignments = F.softmax(-distances, dim=-1)
        
        # Entropy regularization to encourage diverse clusters
        entropy = -(assignments * torch.log(assignments + 1e-8)).sum(dim=-1).mean()
        
        # Distance loss
        min_distances, _ = torch.min(distances, dim=-1)
        distance_loss = min_distances.mean()
        
        loss = distance_loss - 0.01 * entropy  # Balance distance and entropy
        return loss

class ResumeMiniLMTrainer:
    """
    Trainer class for the custom miniLM model
    """
    def __init__(self, model: ResumeMiniLM, tokenizer, config: Dict[str, Any]):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Loss functions
        self.criterion = nn.CrossEntropyLoss()
        self.unsupervised_loss = UnsupervisedLoss()
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.get('learning_rate', 2e-5),
            weight_decay=config.get('weight_decay', 0.01)
        )
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('num_epochs', 10)
        )
        
        logger.info(f"ResumeMiniLMTrainer initialized on device: {self.device}")
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch
        """
        self.model.train()
        total_loss = 0
        total_entity_loss = 0
        total_section_loss = 0
        total_contrastive_loss = 0
        
        for batch_idx, batch in enumerate(dataloader):
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            
            # Forward pass
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Calculate losses
            loss = 0
            
            # Entity classification loss (if labels available)
            if 'entity_labels' in batch:
                entity_labels = batch['entity_labels'].to(self.device)
                entity_loss = self.criterion(
                    outputs['entity_logits'].view(-1, outputs['entity_logits'].size(-1)),
                    entity_labels.view(-1)
                )
                loss += entity_loss
                total_entity_loss += entity_loss.item()
            
            # Section classification loss (if labels available)
            if 'section_labels' in batch:
                section_labels = batch['section_labels'].to(self.device)
                section_loss = self.criterion(outputs['section_logits'], section_labels)
                loss += section_loss
                total_section_loss += section_loss.item()
            
            # Contrastive loss for unsupervised learning
            contrastive_loss = self.unsupervised_loss.contrastive_loss(outputs['contrastive_features'])
            loss += 0.1 * contrastive_loss  # Weight the unsupervised loss
            total_contrastive_loss += contrastive_loss.item()
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                logger.info(f"Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}")
        
        # Update scheduler
        self.scheduler.step()
        
        avg_losses = {
            'total_loss': total_loss / len(dataloader),
            'entity_loss': total_entity_loss / len(dataloader),
            'section_loss': total_section_loss / len(dataloader),
            'contrastive_loss': total_contrastive_loss / len(dataloader)
        }
        
        return avg_losses
    
    def save_model(self, path: str):
        """Save the trained model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a trained model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info(f"Model loaded from {path}")

# Example usage and configuration
def get_model_config() -> Dict[str, Any]:
    """Get default model configuration"""
    return {
        'hidden_size': 768,
        'num_hidden_layers': 6,  # Smaller than full BERT for efficiency
        'num_attention_heads': 12,
        'intermediate_size': 3072,
        'vocab_size': 30522,
        'max_position_embeddings': 512,
        'learning_rate': 2e-5,
        'weight_decay': 0.01,
        'num_epochs': 10,
        'batch_size': 16
    }

if __name__ == "__main__":
    # Initialize model and tokenizer
    config = get_model_config()
    
    # Use BERT tokenizer for compatibility
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # Initialize custom model
    model = ResumeMiniLM(config)
    
    print(f"✅ ResumeMiniLM model initialized")
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"💾 Model size: {sum(p.numel() for p in model.parameters()) * 4 / 1024 / 1024:.2f} MB")
    
    # Test forward pass
    sample_text = "John Smith is a Senior Software Engineer with experience in Python and machine learning."
    inputs = tokenizer(sample_text, return_tensors='pt', padding=True, truncation=True)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    print(f"✅ Forward pass successful")
    print(f"🔍 Output shapes:")
    for key, tensor in outputs.items():
        print(f"  {key}: {tensor.shape}")
    
    print("🚀 Custom miniLM architecture ready for training!")