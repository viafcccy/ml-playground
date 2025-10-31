import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
import pandas as pd

class RecommendationInference:
    """推荐系统推理引擎"""
    
    def __init__(self, model_path='recommendation_model.keras', 
                 metadata_path='model_metadata.pkl'):
        """
        初始化推理引擎
        
        Args:
            model_path: 模型文件路径
            metadata_path: 元数据文件路径
        """
        # 加载模型
        self.model = keras.models.load_model(model_path, compile=False)
        
        # 加载元数据
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        self.num_users = metadata['num_users']
        self.num_items = metadata['num_items']
        self.embedding_dim = metadata['embedding_dim']
        
        print(f"模型加载成功!")
        print(f"支持的用户数: {self.num_users}")
        print(f"支持的物品数: {self.num_items}")
    
    def predict_rating(self, user_id, item_id):
        """
        预测单个用户对单个物品的评分
        
        Args:
            user_id: 用户ID
            item_id: 物品ID
            
        Returns:
            预测的评分 (1-5分)
        """
        if user_id >= self.num_users or user_id < 0:
            raise ValueError(f"用户ID {user_id} 超出范围 [0, {self.num_users-1}]")
        
        if item_id >= self.num_items or item_id < 0:
            raise ValueError(f"物品ID {item_id} 超出范围 [0, {self.num_items-1}]")
        
        # 准备输入
        user_input = np.array([[user_id]])
        item_input = np.array([[item_id]])
        
        # 预测
        prediction = self.model.predict(
            [user_input, item_input], 
            verbose=0
        )[0][0]
        
        # 限制在1-5分范围内
        prediction = np.clip(prediction, 1.0, 5.0)
        
        return float(prediction)
    
    def predict_batch(self, user_ids, item_ids):
        """
        批量预测评分
        
        Args:
            user_ids: 用户ID列表
            item_ids: 物品ID列表
            
        Returns:
            预测评分列表
        """
        user_input = np.array(user_ids).reshape(-1, 1)
        item_input = np.array(item_ids).reshape(-1, 1)
        
        predictions = self.model.predict(
            [user_input, item_input],
            verbose=0
        )
        
        # 限制在1-5分范围内
        predictions = np.clip(predictions, 1.0, 5.0)
        
        return predictions.flatten().tolist()
    
    def recommend_items(self, user_id, top_k=10, exclude_items=None):
        """
        为用户推荐Top-K物品
        
        Args:
            user_id: 用户ID
            top_k: 推荐物品数量
            exclude_items: 要排除的物品ID列表(如用户已交互过的物品)
            
        Returns:
            推荐物品列表 [(item_id, predicted_rating), ...]
        """
        if user_id >= self.num_users or user_id < 0:
            raise ValueError(f"用户ID {user_id} 超出范围 [0, {self.num_users-1}]")
        
        # 准备所有物品
        all_items = list(range(self.num_items))
        
        # 排除已交互的物品
        if exclude_items:
            all_items = [item for item in all_items if item not in exclude_items]
        
        # 批量预测所有物品的评分
        user_ids = [user_id] * len(all_items)
        predictions = self.predict_batch(user_ids, all_items)
        
        # 组合物品ID和预测评分
        item_scores = list(zip(all_items, predictions))
        
        # 按评分降序排序
        item_scores.sort(key=lambda x: x[1], reverse=True)
        
        # 返回Top-K
        return item_scores[:top_k]
    
    def recommend_for_users(self, user_ids, top_k=10):
        """
        为多个用户批量推荐
        
        Args:
            user_ids: 用户ID列表
            top_k: 每个用户推荐的物品数量
            
        Returns:
            字典 {user_id: [(item_id, score), ...]}
        """
        recommendations = {}
        
        for user_id in user_ids:
            recommendations[user_id] = self.recommend_items(user_id, top_k)
        
        return recommendations
    
    def compute_user_similarity(self, user_id1, user_id2, sample_items=100):
        """
        计算两个用户的相似度(基于预测评分的余弦相似度)
        
        Args:
            user_id1: 第一个用户ID
            user_id2: 第二个用户ID
            sample_items: 采样物品数量
            
        Returns:
            相似度分数 (0-1)
        """
        # 随机采样一些物品
        sample_item_ids = np.random.choice(
            self.num_items, 
            min(sample_items, self.num_items), 
            replace=False
        ).tolist()
        
        # 预测两个用户对这些物品的评分
        user1_ratings = self.predict_batch(
            [user_id1] * len(sample_item_ids), 
            sample_item_ids
        )
        user2_ratings = self.predict_batch(
            [user_id2] * len(sample_item_ids), 
            sample_item_ids
        )
        
        # 计算余弦相似度
        user1_vec = np.array(user1_ratings)
        user2_vec = np.array(user2_ratings)
        
        similarity = np.dot(user1_vec, user2_vec) / (
            np.linalg.norm(user1_vec) * np.linalg.norm(user2_vec)
        )
        
        return float(similarity)


def demo_inference():
    """推理系统演示"""
    print("="*60)
    print("推荐系统推理演示")
    print("="*60)
    
    # 初始化推理引擎
    print("\n1. 加载模型...")
    inference_engine = RecommendationInference()
    
    # 演示1: 单个评分预测
    print("\n2. 单个评分预测:")
    user_id = 10
    item_id = 50
    rating = inference_engine.predict_rating(user_id, item_id)
    print(f"用户 {user_id} 对物品 {item_id} 的预测评分: {rating:.2f}")
    
    # 演示2: 批量预测
    print("\n3. 批量评分预测:")
    user_ids = [10, 10, 10, 20, 20]
    item_ids = [50, 51, 52, 100, 101]
    ratings = inference_engine.predict_batch(user_ids, item_ids)
    
    print("批量预测结果:")
    for uid, iid, rat in zip(user_ids, item_ids, ratings):
        print(f"  用户 {uid} -> 物品 {iid}: {rat:.2f}")
    
    # 演示3: Top-K推荐
    print("\n4. Top-10 物品推荐:")
    user_id = 10
    recommendations = inference_engine.recommend_items(user_id, top_k=10)
    
    print(f"为用户 {user_id} 推荐的Top-10物品:")
    for rank, (item_id, score) in enumerate(recommendations, 1):
        print(f"  {rank}. 物品 {item_id} (预测评分: {score:.2f})")
    
    # 演示4: 排除已交互物品的推荐
    print("\n5. 排除已交互物品后的推荐:")
    exclude_items = [50, 51, 52, 53, 54]  # 假设用户已经交互过这些物品
    recommendations = inference_engine.recommend_items(
        user_id, 
        top_k=5, 
        exclude_items=exclude_items
    )
    
    print(f"为用户 {user_id} 推荐 (排除物品 {exclude_items}):")
    for rank, (item_id, score) in enumerate(recommendations, 1):
        print(f"  {rank}. 物品 {item_id} (预测评分: {score:.2f})")
    
    # 演示5: 多用户批量推荐
    print("\n6. 多用户批量推荐:")
    user_ids = [5, 10, 15]
    batch_recommendations = inference_engine.recommend_for_users(user_ids, top_k=3)
    
    for uid, recs in batch_recommendations.items():
        print(f"用户 {uid}:")
        for rank, (item_id, score) in enumerate(recs, 1):
            print(f"  {rank}. 物品 {item_id} (评分: {score:.2f})")
    
    # 演示6: 用户相似度
    print("\n7. 用户相似度计算:")
    user1, user2 = 10, 20
    similarity = inference_engine.compute_user_similarity(user1, user2)
    print(f"用户 {user1} 和用户 {user2} 的相似度: {similarity:.4f}")
    
    user1, user2 = 10, 11
    similarity = inference_engine.compute_user_similarity(user1, user2)
    print(f"用户 {user1} 和用户 {user2} 的相似度: {similarity:.4f}")
    
    print("\n" + "="*60)
    print("推理演示完成!")
    print("="*60)


if __name__ == "__main__":
    demo_inference()