import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
from sklearn.model_selection import train_test_split
import pickle

# 设置随机种子保证可复现性
np.random.seed(42)
tf.random.set_seed(42)

class RecommendationModel:
    """协同过滤推荐模型"""
    
    def __init__(self, num_users, num_items, embedding_dim=32):
        """
        初始化推荐模型
        
        Args:
            num_users: 用户数量
            num_items: 物品数量
            embedding_dim: 嵌入向量维度
        """
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.model = self._build_model()
    
    def _build_model(self):
        """构建神经协同过滤模型"""
        # 用户输入
        user_input = layers.Input(shape=(1,), name='user_input')
        user_embedding = layers.Embedding(
            self.num_users, 
            self.embedding_dim, 
            name='user_embedding'
        )(user_input)
        user_vec = layers.Flatten()(user_embedding)
        
        # 物品输入
        item_input = layers.Input(shape=(1,), name='item_input')
        item_embedding = layers.Embedding(
            self.num_items, 
            self.embedding_dim, 
            name='item_embedding'
        )(item_input)
        item_vec = layers.Flatten()(item_embedding)
        
        # 拼接用户和物品向量
        concat = layers.Concatenate()([user_vec, item_vec])
        
        # 全连接层
        dense1 = layers.Dense(128, activation='relu')(concat)
        dropout1 = layers.Dropout(0.2)(dense1)
        dense2 = layers.Dense(64, activation='relu')(dropout1)
        dropout2 = layers.Dropout(0.2)(dense2)
        dense3 = layers.Dense(32, activation='relu')(dropout2)
        
        # 输出层 - 预测评分 (直接输出1-5分)
        output = layers.Dense(1, activation='linear', name='output')(dense3)
        
        model = keras.Model(
            inputs=[user_input, item_input], 
            outputs=output,
            name='recommendation_model'
        )
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        """编译模型"""
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate),
            loss=keras.losses.MeanSquaredError(),
            metrics=[keras.metrics.MeanAbsoluteError()]
        )
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=64):
        """训练模型"""
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=0.00001
        )
        
        history = self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        return history
    
    def save_model(self, model_path='recommendation_model.keras', 
                   metadata_path='model_metadata.pkl'):
        """保存模型和元数据"""
        # 使用新的 .keras 格式保存
        self.model.save(model_path)
        
        metadata = {
            'num_users': self.num_users,
            'num_items': self.num_items,
            'embedding_dim': self.embedding_dim
        }
        
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"模型已保存到 {model_path}")
        print(f"元数据已保存到 {metadata_path}")


def generate_sample_data(num_users=1000, num_items=500, num_ratings=10000):
    """
    生成示例数据集
    
    Returns:
        DataFrame with columns: user_id, item_id, rating
    """
    np.random.seed(42)
    
    # 随机生成用户-物品交互数据
    user_ids = np.random.randint(0, num_users, num_ratings)
    item_ids = np.random.randint(0, num_items, num_ratings)
    
    # 生成评分 (1-5分),添加一些模式
    ratings = []
    for user, item in zip(user_ids, item_ids):
        # 创建一些用户和物品的偏好模式
        base_rating = 3.0
        user_bias = (user % 10) * 0.2 - 1.0  # 用户偏好
        item_bias = (item % 10) * 0.2 - 1.0  # 物品质量
        noise = np.random.normal(0, 0.5)
        
        rating = base_rating + user_bias + item_bias + noise
        rating = np.clip(rating, 1, 5)  # 限制在1-5分
        ratings.append(rating)
    
    data = pd.DataFrame({
        'user_id': user_ids,
        'item_id': item_ids,
        'rating': ratings
    })
    
    # 去重,保留每个用户-物品对的平均评分
    data = data.groupby(['user_id', 'item_id'])['rating'].mean().reset_index()
    
    return data


def prepare_data(data):
    """准备训练数据"""
    # 分离特征和标签
    X = [data['user_id'].values, data['item_id'].values]
    y = data['rating'].values
    
    # 划分训练集和验证集
    indices = np.arange(len(data))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)
    
    X_train = [X[0][train_idx], X[1][train_idx]]
    y_train = y[train_idx]
    X_val = [X[0][val_idx], X[1][val_idx]]
    y_val = y[val_idx]
    
    return X_train, y_train, X_val, y_val


if __name__ == "__main__":
    print("="*50)
    print("推荐系统模型训练")
    print("="*50)
    
    # 1. 生成示例数据
    print("\n1. 生成示例数据...")
    data = generate_sample_data(num_users=1000, num_items=500, num_ratings=10000)
    print(f"数据集大小: {len(data)} 条评分记录")
    print(f"用户数: {data['user_id'].nunique()}")
    print(f"物品数: {data['item_id'].nunique()}")
    print(f"评分范围: {data['rating'].min():.2f} - {data['rating'].max():.2f}")
    
    # 保存数据集
    data.to_csv('training_data.csv', index=False)
    print("数据已保存到 training_data.csv")
    
    # 2. 准备训练数据
    print("\n2. 准备训练数据...")
    X_train, y_train, X_val, y_val = prepare_data(data)
    print(f"训练集大小: {len(y_train)}")
    print(f"验证集大小: {len(y_val)}")
    
    # 3. 创建和训练模型
    print("\n3. 创建推荐模型...")
    num_users = data['user_id'].max() + 1
    num_items = data['item_id'].max() + 1
    
    rec_model = RecommendationModel(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=32
    )
    
    rec_model.compile_model(learning_rate=0.001)
    print(rec_model.model.summary())
    
    # 4. 训练模型
    print("\n4. 开始训练...")
    history = rec_model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=50,
        batch_size=64
    )
    
    # 5. 评估模型
    print("\n5. 模型评估...")
    train_loss, train_mae = rec_model.model.evaluate(X_train, y_train, verbose=0)
    val_loss, val_mae = rec_model.model.evaluate(X_val, y_val, verbose=0)
    
    print(f"训练集 - Loss: {train_loss:.4f}, MAE: {train_mae:.4f}")
    print(f"验证集 - Loss: {val_loss:.4f}, MAE: {val_mae:.4f}")
    
    # 6. 保存模型
    print("\n6. 保存模型...")
    rec_model.save_model()
    
    print("\n" + "="*50)
    print("训练完成!")
    print("="*50)