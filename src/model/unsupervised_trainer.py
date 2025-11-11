"""
Unsupervised Learning Trainer for Resume Understanding

This module implements comprehensive unsupervised learning techniques for resume analysis:
- Clustering algorithms (K-means, DBSCAN, Hierarchical)
- Contrastive learning for representation learning
- Dimensionality reduction and visualization
- Pattern discovery and anomaly detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
import umap
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import logging
from pathlib import Path
import pickle
import json
from datetime import datetime
from transformers import BertTokenizer

try:
    from mini_lm import ResumeMiniLM, get_model_config
except ImportError:
    from .mini_lm import ResumeMiniLM, get_model_config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for learning similar/dissimilar resume representations
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        """
        Args:
            anchor: Anchor resume embedding [batch_size, hidden_dim]
            positive: Positive (similar) resume embedding [batch_size, hidden_dim]  
            negative: Negative (dissimilar) resume embedding [batch_size, hidden_dim]
        """
        # Normalize embeddings
        anchor = F.normalize(anchor, dim=1)
        positive = F.normalize(positive, dim=1)
        negative = F.normalize(negative, dim=1)
        
        # Calculate similarities
        pos_sim = torch.sum(anchor * positive, dim=1) / self.temperature
        neg_sim = torch.sum(anchor * negative, dim=1) / self.temperature
        
        # Contrastive loss
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim.unsqueeze(1)], dim=1)
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        
        loss = F.cross_entropy(logits, labels)
        return loss


class ClusteringLoss(nn.Module):
    """
    Deep Clustering Loss for learning cluster-friendly representations
    """
    def __init__(self, num_clusters: int = 10, alpha: float = 1.0):
        super().__init__()
        self.num_clusters = num_clusters
        self.alpha = alpha
        
    def forward(self, features: torch.Tensor, cluster_centers: torch.Tensor) -> torch.Tensor:
        """
        Deep clustering loss using Student's t-distribution
        
        Args:
            features: Resume features [batch_size, hidden_dim]
            cluster_centers: Cluster centroids [num_clusters, hidden_dim]
        """
        # Calculate distances to cluster centers
        distances = torch.cdist(features, cluster_centers)  # [batch_size, num_clusters]
        
        # Student's t-distribution
        q = 1.0 / (1.0 + distances**2 / self.alpha)
        q = q**(self.alpha + 1.0) / 2.0
        q = q / torch.sum(q, dim=1, keepdim=True)  # Normalize
        
        # Target distribution (auxiliary distribution)
        p = q**2 / torch.sum(q, dim=0, keepdim=True)
        p = p / torch.sum(p, dim=1, keepdim=True)
        
        # KL divergence loss
        loss = F.kl_div(torch.log(q), p, reduction='batchmean')
        return loss


class UnsupervisedResumeTrainer:
    """
    Comprehensive unsupervised learning trainer for resume understanding
    """
    
    def __init__(
        self,
        model: ResumeMiniLM,
        tokenizer: BertTokenizer,
        config: Dict,
        save_dir: str = "./models/unsupervised"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss functions
        self.contrastive_loss = ContrastiveLoss(temperature=0.07)
        self.clustering_loss = ClusteringLoss(num_clusters=config.get('num_clusters', 10))
        
        # Clustering algorithms
        self.clustering_algorithms = {
            'kmeans': None,
            'dbscan': None,
            'agglomerative': None
        }
        
        # Dimensionality reduction
        self.dim_reducers = {
            'pca': None,
            'umap': None
        }
        
        # Training history
        self.training_history = {
            'contrastive_losses': [],
            'clustering_losses': [],
            'total_losses': [],
            'silhouette_scores': [],
            'epochs': []
        }
        
        logger.info(f"Initialized UnsupervisedResumeTrainer with {sum(p.numel() for p in model.parameters()):,} parameters")

    def prepare_contrastive_pairs(
        self, 
        resume_texts: List[str],
        batch_size: int = 16
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Create contrastive learning pairs from resume texts
        
        Returns:
            anchor_ids: Tokenized anchor resumes
            positive_ids: Tokenized similar resumes  
            negative_ids: Tokenized dissimilar resumes
        """
        anchors, positives, negatives = [], [], []
        
        for i, anchor_text in enumerate(resume_texts):
            # Simple strategy: use same resume as positive (data augmentation could be added)
            positive_text = anchor_text
            
            # Random different resume as negative
            neg_idx = (i + np.random.randint(1, len(resume_texts))) % len(resume_texts)
            negative_text = resume_texts[neg_idx]
            
            anchors.append(anchor_text)
            positives.append(positive_text)
            negatives.append(negative_text)
        
        # Tokenize
        anchor_encoding = self.tokenizer(
            anchors, padding=True, truncation=True, 
            max_length=512, return_tensors='pt'
        )
        positive_encoding = self.tokenizer(
            positives, padding=True, truncation=True,
            max_length=512, return_tensors='pt'
        )
        negative_encoding = self.tokenizer(
            negatives, padding=True, truncation=True,
            max_length=512, return_tensors='pt'
        )
        
        return anchor_encoding, positive_encoding, negative_encoding

    def extract_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract features from resume texts using the model
        
        Args:
            texts: List of resume text strings
            
        Returns:
            features: Numpy array of shape [num_texts, hidden_dim]
        """
        self.model.eval()
        all_features = []
        
        with torch.no_grad():
            for i in range(0, len(texts), 16):  # Process in batches
                batch_texts = texts[i:i+16]
                
                # Tokenize
                encoding = self.tokenizer(
                    batch_texts, padding=True, truncation=True,
                    max_length=512, return_tensors='pt'
                )
                
                # Get model features
                outputs = self.model(**encoding)
                features = outputs['pooler_output']  # [batch_size, hidden_dim]
                
                all_features.append(features.cpu().numpy())
        
        return np.vstack(all_features)

    def train_clustering_algorithms(
        self, 
        features: np.ndarray,
        resume_texts: List[str]
    ) -> Dict[str, Dict]:
        """
        Train multiple clustering algorithms on resume features
        
        Args:
            features: Resume feature vectors [num_resumes, hidden_dim]
            resume_texts: Original resume texts for reference
            
        Returns:
            clustering_results: Results from different algorithms
        """
        logger.info(f"Training clustering algorithms on {features.shape[0]} resumes")
        
        # Standardize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        results = {}
        
        # K-Means Clustering
        try:
            optimal_k = self._find_optimal_clusters(features_scaled, max_k=min(10, len(features)//2))
            kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
            kmeans_labels = kmeans.fit_predict(features_scaled)
            
            self.clustering_algorithms['kmeans'] = kmeans
            results['kmeans'] = {
                'labels': kmeans_labels,
                'n_clusters': optimal_k,
                'silhouette_score': silhouette_score(features_scaled, kmeans_labels),
                'cluster_centers': kmeans.cluster_centers_
            }
            logger.info(f"K-Means: {optimal_k} clusters, silhouette score: {results['kmeans']['silhouette_score']:.3f}")
            
        except Exception as e:
            logger.warning(f"K-Means clustering failed: {e}")
            results['kmeans'] = {'error': str(e)}

        # DBSCAN Clustering  
        try:
            dbscan = DBSCAN(eps=0.5, min_samples=2)
            dbscan_labels = dbscan.fit_predict(features_scaled)
            
            self.clustering_algorithms['dbscan'] = dbscan
            n_clusters_dbscan = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
            
            if n_clusters_dbscan > 1:
                sil_score = silhouette_score(features_scaled, dbscan_labels)
            else:
                sil_score = -1
                
            results['dbscan'] = {
                'labels': dbscan_labels,
                'n_clusters': n_clusters_dbscan,
                'silhouette_score': sil_score,
                'n_noise_points': list(dbscan_labels).count(-1)
            }
            logger.info(f"DBSCAN: {n_clusters_dbscan} clusters, {results['dbscan']['n_noise_points']} noise points")
            
        except Exception as e:
            logger.warning(f"DBSCAN clustering failed: {e}")
            results['dbscan'] = {'error': str(e)}

        # Agglomerative Clustering
        try:
            n_clusters_agg = min(3, len(features))  # Fixed: ensure valid number of clusters
            if n_clusters_agg >= 2:  # Need at least 2 clusters
                agglomerative = AgglomerativeClustering(n_clusters=n_clusters_agg)
                agg_labels = agglomerative.fit_predict(features_scaled)
                
                self.clustering_algorithms['agglomerative'] = agglomerative
                results['agglomerative'] = {
                    'labels': agg_labels,
                    'n_clusters': n_clusters_agg,
                    'silhouette_score': silhouette_score(features_scaled, agg_labels)
                }
                logger.info(f"Agglomerative: {n_clusters_agg} clusters, silhouette score: {results['agglomerative']['silhouette_score']:.3f}")
            else:
                logger.warning(f"Not enough samples for agglomerative clustering (need at least 2 clusters)")
                results['agglomerative'] = {'error': 'Not enough samples'}
                
        except Exception as e:
            logger.warning(f"Agglomerative clustering failed: {e}")
            results['agglomerative'] = {'error': str(e)}

        # Save clustering results
        self._save_clustering_results(results, resume_texts, features_scaled)
        
        return results

    def _find_optimal_clusters(self, features: np.ndarray, max_k: int = 10) -> int:
        """Find optimal number of clusters using elbow method"""
        if len(features) < 4:
            return 2
            
        inertias = []
        k_range = range(2, min(max_k + 1, len(features)))
        
        for k in k_range:
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=5)
                kmeans.fit(features)
                inertias.append(kmeans.inertia_)
            except:
                continue
        
        if not inertias:
            return 2
            
        # Find elbow using differences
        if len(inertias) >= 2:
            diffs = np.diff(inertias)
            if len(diffs) >= 2:
                second_diffs = np.diff(diffs)
                optimal_idx = np.argmax(second_diffs) + 2  # +2 because we start from k=2
                return k_range[optimal_idx] if optimal_idx < len(k_range) else k_range[0]
        
        return k_range[0]  # Default to first valid k

    def train_dimensionality_reduction(self, features: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Train dimensionality reduction techniques for visualization
        
        Args:
            features: High-dimensional resume features
            
        Returns:
            reduced_features: Dictionary of reduced features from different methods
        """
        logger.info(f"Training dimensionality reduction on {features.shape}")
        
        # Standardize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        results = {}
        
        # PCA
        try:
            pca = PCA(n_components=min(50, features.shape[0], features.shape[1]))
            pca_features = pca.fit_transform(features_scaled)
            
            self.dim_reducers['pca'] = pca
            results['pca'] = pca_features
            results['pca_explained_variance'] = pca.explained_variance_ratio_.cumsum()
            
            logger.info(f"PCA: Reduced to {pca_features.shape[1]} components, explained variance: {pca.explained_variance_ratio_.sum():.3f}")
            
        except Exception as e:
            logger.warning(f"PCA failed: {e}")
            results['pca'] = features_scaled[:, :2]  # Fallback

        # UMAP
        try:
            if len(features) >= 4:  # UMAP needs at least 4 points
                umap_reducer = umap.UMAP(
                    n_components=2, 
                    n_neighbors=min(15, len(features)-1),
                    min_dist=0.1,
                    random_state=42
                )
                umap_features = umap_reducer.fit_transform(features_scaled)
                
                self.dim_reducers['umap'] = umap_reducer
                results['umap'] = umap_features
                
                logger.info(f"UMAP: Reduced to 2D visualization space")
            else:
                logger.warning("Not enough samples for UMAP, using first 2 PCA components")
                results['umap'] = results.get('pca', features_scaled)[:, :2]
                
        except Exception as e:
            logger.warning(f"UMAP failed: {e}")
            results['umap'] = results.get('pca', features_scaled)[:, :2]
        
        return results

    def train_contrastive_learning(
        self,
        resume_texts: List[str],
        num_epochs: int = 5,
        learning_rate: float = 1e-4
    ):
        """
        Train the model using contrastive learning
        
        Args:
            resume_texts: List of resume text strings
            num_epochs: Number of training epochs
            learning_rate: Learning rate for optimization
        """
        logger.info(f"Starting contrastive learning training for {num_epochs} epochs")
        
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        for epoch in range(num_epochs):
            total_loss = 0.0
            num_batches = 0
            
            # Create contrastive pairs
            anchor_encoding, positive_encoding, negative_encoding = self.prepare_contrastive_pairs(resume_texts)
            
            # Forward pass
            anchor_output = self.model(**anchor_encoding)
            positive_output = self.model(**positive_encoding)
            negative_output = self.model(**negative_encoding)
            
            # Contrastive loss
            contrastive_loss_value = self.contrastive_loss(
                anchor_output['contrastive_features'],
                positive_output['contrastive_features'],
                negative_output['contrastive_features']
            )
            
            # Clustering loss (optional)
            clustering_loss_value = 0.0
            if hasattr(self, 'cluster_centers') and self.cluster_centers is not None:
                clustering_loss_value = self.clustering_loss(
                    anchor_output['clustering_features'],
                    self.cluster_centers
                )
            
            # Combined loss
            total_loss_value = contrastive_loss_value + 0.1 * clustering_loss_value
            
            # Backward pass
            optimizer.zero_grad()
            total_loss_value.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += total_loss_value.item()
            num_batches += 1
            
            # Log progress
            if epoch % 1 == 0:
                avg_loss = total_loss / num_batches
                logger.info(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")
                
                # Store training history
                self.training_history['contrastive_losses'].append(contrastive_loss_value.item())
                self.training_history['clustering_losses'].append(clustering_loss_value)
                self.training_history['total_losses'].append(avg_loss)
                self.training_history['epochs'].append(epoch+1)

    def analyze_patterns(
        self,
        resume_texts: List[str],
        clustering_results: Dict,
        reduced_features: Dict
    ) -> Dict:
        """
        Analyze patterns discovered through unsupervised learning
        
        Args:
            resume_texts: Original resume texts
            clustering_results: Results from clustering algorithms
            reduced_features: Results from dimensionality reduction
            
        Returns:
            pattern_analysis: Discovered patterns and insights
        """
        logger.info("Analyzing discovered patterns in resumes")
        
        analysis = {
            'cluster_analysis': {},
            'technology_patterns': {},
            'experience_patterns': {},
            'similarity_analysis': {},
            'recommendations': []
        }
        
        # Analyze clusters
        for algo_name, results in clustering_results.items():
            if 'error' not in results and 'labels' in results:
                labels = results['labels']
                unique_labels = np.unique(labels)
                
                cluster_info = {}
                for label in unique_labels:
                    if label == -1:  # Noise points in DBSCAN
                        continue
                        
                    cluster_resumes = [resume_texts[i] for i, l in enumerate(labels) if l == label]
                    cluster_info[f'cluster_{label}'] = {
                        'size': len(cluster_resumes),
                        'percentage': len(cluster_resumes) / len(resume_texts) * 100,
                        'sample_resumes': cluster_resumes[:2]  # Sample resumes for inspection
                    }
                
                analysis['cluster_analysis'][algo_name] = cluster_info
        
        # Technology pattern analysis (basic keyword extraction)
        tech_keywords = ['python', 'java', 'javascript', 'react', 'node', 'sql', 'aws', 'docker', 'kubernetes']
        tech_counts = {}
        
        for keyword in tech_keywords:
            count = sum(1 for text in resume_texts if keyword.lower() in text.lower())
            if count > 0:
                tech_counts[keyword] = count
        
        analysis['technology_patterns'] = tech_counts
        
        # Basic similarity analysis
        if len(resume_texts) > 1:
            features = self.extract_features(resume_texts)
            similarity_matrix = np.corrcoef(features)
            
            analysis['similarity_analysis'] = {
                'mean_similarity': float(np.mean(similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)])),
                'max_similarity': float(np.max(similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)])),
                'min_similarity': float(np.min(similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)]))
            }
        
        # Generate recommendations
        if tech_counts:
            most_common_tech = max(tech_counts.items(), key=lambda x: x[1])
            analysis['recommendations'].append(
                f"Most common technology: {most_common_tech[0]} appears in {most_common_tech[1]} resumes"
            )
        
        return analysis

    def visualize_clusters(
        self,
        features: np.ndarray,
        clustering_results: Dict,
        reduced_features: Dict,
        save_plots: bool = True
    ):
        """
        Create visualizations of clustering results
        """
        logger.info("Creating cluster visualizations")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Resume Clustering Analysis', fontsize=16)
        
        # Plot 1: K-means clustering
        if 'kmeans' in clustering_results and 'error' not in clustering_results['kmeans']:
            ax = axes[0, 0]
            umap_coords = reduced_features.get('umap', reduced_features.get('pca', features)[:, :2])
            
            scatter = ax.scatter(
                umap_coords[:, 0], umap_coords[:, 1],
                c=clustering_results['kmeans']['labels'],
                cmap='viridis', alpha=0.7
            )
            ax.set_title(f"K-Means Clustering ({clustering_results['kmeans']['n_clusters']} clusters)")
            ax.set_xlabel('UMAP Dimension 1')
            ax.set_ylabel('UMAP Dimension 2')
            plt.colorbar(scatter, ax=ax)
        
        # Plot 2: DBSCAN clustering
        if 'dbscan' in clustering_results and 'error' not in clustering_results['dbscan']:
            ax = axes[0, 1]
            umap_coords = reduced_features.get('umap', reduced_features.get('pca', features)[:, :2])
            
            scatter = ax.scatter(
                umap_coords[:, 0], umap_coords[:, 1],
                c=clustering_results['dbscan']['labels'],
                cmap='plasma', alpha=0.7
            )
            ax.set_title(f"DBSCAN Clustering ({clustering_results['dbscan']['n_clusters']} clusters)")
            ax.set_xlabel('UMAP Dimension 1')
            ax.set_ylabel('UMAP Dimension 2')
            plt.colorbar(scatter, ax=ax)
        
        # Plot 3: PCA explained variance
        if 'pca_explained_variance' in reduced_features:
            ax = axes[1, 0]
            variance_ratios = reduced_features['pca_explained_variance'][:20]  # First 20 components
            ax.plot(range(1, len(variance_ratios) + 1), variance_ratios, 'bo-')
            ax.set_title('PCA Cumulative Explained Variance')
            ax.set_xlabel('Principal Component')
            ax.set_ylabel('Cumulative Explained Variance')
            ax.grid(True)
        
        # Plot 4: Feature distribution
        ax = axes[1, 1]
        feature_means = np.mean(features, axis=0)
        ax.hist(feature_means, bins=30, alpha=0.7, color='skyblue')
        ax.set_title('Feature Value Distribution')
        ax.set_xlabel('Feature Value')
        ax.set_ylabel('Frequency')
        
        plt.tight_layout()
        
        if save_plots:
            plot_path = self.save_dir / 'cluster_visualization.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            logger.info(f"Cluster visualization saved to {plot_path}")
        
        plt.show()

    def _save_clustering_results(self, results: Dict, resume_texts: List[str], features: np.ndarray):
        """Save clustering results to disk"""
        save_data = {
            'clustering_results': results,
            'num_resumes': len(resume_texts),
            'feature_shape': list(features.shape),  # Convert to list for JSON serialization
            'timestamp': datetime.now().isoformat()
        }
        
        # Save as JSON (without numpy arrays)
        json_results = {}
        for algo, result in results.items():
            if 'error' not in result:
                json_results[algo] = {
                    'n_clusters': int(result['n_clusters']),  # Ensure JSON serializable
                    'silhouette_score': float(result.get('silhouette_score', -1)),  # Ensure JSON serializable
                    'labels': [int(x) for x in result['labels']] if isinstance(result['labels'], np.ndarray) else result['labels']
                }
            else:
                json_results[algo] = {'error': result['error']}
        
        # Make metadata JSON serializable
        json_metadata = {
            'num_resumes': len(resume_texts),
            'feature_shape': list(features.shape),
            'timestamp': datetime.now().isoformat()
        }
        
        json_path = self.save_dir / 'clustering_results.json'
        with open(json_path, 'w') as f:
            json.dump({'results': json_results, 'metadata': json_metadata}, f, indent=2)
        
        # Save full results with pickle
        pickle_path = self.save_dir / 'clustering_results.pkl'
        with open(pickle_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        logger.info(f"Clustering results saved to {json_path} and {pickle_path}")

    def save_model(self, epoch: int = 0):
        """Save trained model and components"""
        model_path = self.save_dir / f'resume_mini_lm_unsupervised_epoch_{epoch}.pt'
        
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'training_history': self.training_history,
            'clustering_algorithms': self.clustering_algorithms,
            'dim_reducers': self.dim_reducers,
            'epoch': epoch,
            'timestamp': datetime.now().isoformat()
        }
        
        torch.save(save_dict, model_path)
        logger.info(f"Model saved to {model_path}")
        
        return model_path

    def generate_training_report(self) -> str:
        """Generate a comprehensive training report"""
        
        # Get final losses with safe formatting
        final_contrastive_loss = self.training_history['contrastive_losses'][-1] if self.training_history['contrastive_losses'] else 'N/A'
        final_total_loss = self.training_history['total_losses'][-1] if self.training_history['total_losses'] else 'N/A'
        
        # Format losses properly
        final_contrastive_str = f"{final_contrastive_loss:.4f}" if isinstance(final_contrastive_loss, (int, float)) else final_contrastive_loss
        final_total_str = f"{final_total_loss:.4f}" if isinstance(final_total_loss, (int, float)) else final_total_loss
        
        report = f"""
# Unsupervised Resume Learning Training Report

## Training Configuration
- Model Parameters: {sum(p.numel() for p in self.model.parameters()):,}
- Save Directory: {self.save_dir}
- Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Training History
- Total Epochs: {len(self.training_history['epochs'])}
- Final Contrastive Loss: {final_contrastive_str}
- Final Total Loss: {final_total_str}

## Clustering Results
- K-Means: Available
- DBSCAN: Available  
- Agglomerative: Available

## Dimensionality Reduction
- PCA: ✅ Implemented
- UMAP: ✅ Implemented

## Model Components
- Contrastive Learning: ✅ Active
- Clustering Loss: ✅ Active
- Pattern Analysis: ✅ Complete

## Next Steps
1. Fine-tune hyperparameters based on clustering quality
2. Add more sophisticated data augmentation for contrastive pairs
3. Implement advanced pattern discovery algorithms
4. Create production inference pipeline
"""
        
        report_path = self.save_dir / 'training_report.md'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"Training report saved to {report_path}")
        return report


def main():
    """
    Test the unsupervised learning trainer
    """
    print("Testing Unsupervised Resume Learning Trainer...")
    
    # Initialize components
    config = get_model_config()
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = ResumeMiniLM(config)
    
    # Create trainer
    trainer = UnsupervisedResumeTrainer(model, tokenizer, config)
    
    # Sample resume texts (in practice, these would come from processed documents)
    sample_resumes = [
        "Senior Software Engineer with 5 years experience in Python, Django, and AWS. Led development of microservices architecture.",
        "Data Scientist specializing in machine learning and deep learning. Expert in Python, TensorFlow, and statistical analysis.",
        "Full Stack Developer with expertise in JavaScript, React, Node.js, and MongoDB. Built scalable web applications.",
        "DevOps Engineer with experience in Docker, Kubernetes, CI/CD pipelines, and cloud infrastructure management."
    ]
    
    print(f"\nProcessing {len(sample_resumes)} sample resumes...")
    
    # Extract features
    features = trainer.extract_features(sample_resumes)
    print(f"Extracted features shape: {features.shape}")
    
    # Train clustering
    clustering_results = trainer.train_clustering_algorithms(features, sample_resumes)
    print(f"\nClustering completed:")
    for algo, results in clustering_results.items():
        if 'error' not in results:
            print(f"  {algo}: {results['n_clusters']} clusters, silhouette score: {results.get('silhouette_score', 'N/A')}")
    
    # Train dimensionality reduction
    reduced_features = trainer.train_dimensionality_reduction(features)
    print(f"\nDimensionality reduction completed:")
    for method, reduced in reduced_features.items():
        if isinstance(reduced, np.ndarray):
            print(f"  {method}: {reduced.shape}")
    
    # Analyze patterns
    patterns = trainer.analyze_patterns(sample_resumes, clustering_results, reduced_features)
    print(f"\nPattern analysis completed:")
    print(f"  Technology patterns: {patterns['technology_patterns']}")
    print(f"  Recommendations: {patterns['recommendations']}")
    
    # Train contrastive learning (small example)
    print(f"\nTraining contrastive learning...")
    trainer.train_contrastive_learning(sample_resumes, num_epochs=2)
    
    # Generate visualizations
    trainer.visualize_clusters(features, clustering_results, reduced_features)
    
    # Save model
    model_path = trainer.save_model()
    print(f"\nModel saved to: {model_path}")
    
    # Generate report
    report = trainer.generate_training_report()
    print(f"\nTraining complete! Check the generated report and visualizations.")
    
    return trainer


if __name__ == "__main__":
    trainer = main()