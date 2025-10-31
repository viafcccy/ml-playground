import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
import json

print("╔" + "="*68 + "╗")
print("║" + " "*20 + "可视化已保存的推荐模型" + " "*20 + "║")
print("╚" + "="*68 + "╝")

# ============================================================================
# 配置：修改这里的文件路径
# ============================================================================
MODEL_PATH = 'recommendation_model.keras'  # 你的 .keras 文件路径
METADATA_PATH = 'model_metadata.pkl'       # 你的 .pkl 文件路径

# ============================================================================
# 1. 加载模型和元数据
# ============================================================================
print("\n" + "="*70)
print("1. 加载模型文件")
print("="*70)

# 检查文件是否存在
if not os.path.exists(MODEL_PATH):
    print(f"❌ 错误: 找不到模型文件 '{MODEL_PATH}'")
    print(f"   当前目录: {os.getcwd()}")
    print(f"   目录下的文件: {os.listdir('.')}")
    exit(1)

if not os.path.exists(METADATA_PATH):
    print(f"❌ 错误: 找不到元数据文件 '{METADATA_PATH}'")
    exit(1)

# 加载模型
print(f"\n加载模型: {MODEL_PATH}")
try:
    model = keras.models.load_model(MODEL_PATH, compile=False)
    print("✓ 模型加载成功!")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    exit(1)

# 加载元数据
print(f"\n加载元数据: {METADATA_PATH}")
try:
    with open(METADATA_PATH, 'rb') as f:
        metadata = pickle.load(f)
    print("✓ 元数据加载成功!")
    print("\n元数据内容:")
    for key, value in metadata.items():
        print(f"  {key}: {value}")
except Exception as e:
    print(f"❌ 元数据加载失败: {e}")
    metadata = {}

# ============================================================================
# 2. 基础信息展示
# ============================================================================
print("\n" + "="*70)
print("2. 模型基础信息")
print("="*70)

print(f"\n模型名称: {model.name}")
print(f"输入层数: {len(model.inputs)}")
print(f"输出层数: {len(model.outputs)}")
print(f"总层数: {len(model.layers)}")

# 输入信息
print(f"\n输入信息:")
for i, inp in enumerate(model.inputs):
    print(f"  输入{i+1}: {inp.name}")
    print(f"    形状: {inp.shape}")
    print(f"    数据类型: {inp.dtype}")

# 输出信息
print(f"\n输出信息:")
for i, out in enumerate(model.outputs):
    print(f"  输出{i+1}: {out.name}")
    print(f"    形状: {out.shape}")
    print(f"    数据类型: {out.dtype}")

# 参数统计
total_params = model.count_params()
trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
non_trainable_params = total_params - trainable_params

print(f"\n参数统计:")
print(f"  总参数: {total_params:,}")
print(f"  可训练参数: {trainable_params:,}")
print(f"  不可训练参数: {non_trainable_params:,}")

# ============================================================================
# 3. model.summary() 详细展示
# ============================================================================
print("\n" + "="*70)
print("3. 模型结构摘要 (model.summary)")
print("="*70)
print()

model.summary()

# 保存到文件
summary_file = 'model_summary_output.txt'
with open(summary_file, 'w', encoding='utf-8') as f:
    model.summary(print_fn=lambda x: f.write(x + '\n'))
print(f"\n✓ 模型摘要已保存到 '{summary_file}'")

# ============================================================================
# 4. 逐层详细信息
# ============================================================================
print("\n" + "="*70)
print("4. 逐层详细信息")
print("="*70)

for i, layer in enumerate(model.layers):
    print(f"\n{'─'*70}")
    print(f"层 {i+1}/{len(model.layers)}: {layer.name}")
    print(f"{'─'*70}")
    print(f"类型: {layer.__class__.__name__}")
    
    # 输入输出形状
    try:
        if isinstance(layer.input_shape, list):
            print(f"输入形状: {[str(s) for s in layer.input_shape]}")
        else:
            print(f"输入形状: {layer.input_shape}")
        
        if isinstance(layer.output_shape, list):
            print(f"输出形状: {[str(s) for s in layer.output_shape]}")
        else:
            print(f"输出形状: {layer.output_shape}")
    except:
        print("输入/输出形状: 无法获取")
    
    # 参数统计
    layer_params = layer.count_params()
    print(f"参数数量: {layer_params:,}")
    
    # 层特定配置
    if hasattr(layer, 'get_config'):
        config = layer.get_config()
        important_configs = {}
        
        # 提取重要配置
        if 'units' in config:
            important_configs['神经元数'] = config['units']
        if 'activation' in config and config['activation'] is not None:
            important_configs['激活函数'] = config['activation']
        if 'rate' in config:
            important_configs['丢弃率'] = config['rate']
        if 'input_dim' in config:
            important_configs['输入维度'] = config['input_dim']
        if 'output_dim' in config:
            important_configs['输出维度'] = config['output_dim']
        
        if important_configs:
            print("配置:")
            for key, value in important_configs.items():
                print(f"  {key}: {value}")
    
    # 权重信息
    if layer.weights:
        print(f"权重:")
        for weight in layer.weights:
            print(f"  {weight.name}: shape={weight.shape}, size={tf.size(weight).numpy():,}")

# ============================================================================
# 5. 生成可视化图片
# ============================================================================
print("\n" + "="*70)
print("5. 生成可视化图片")
print("="*70)

try:
    # 基础版本
    basic_img = 'model_structure_basic.png'
    keras.utils.plot_model(
        model,
        to_file=basic_img,
        show_shapes=False,
        show_layer_names=True,
        rankdir='TB',
        dpi=150
    )
    print(f"✓ 基础结构图已保存: {basic_img}")
    
    # 详细版本
    detailed_img = 'model_structure_detailed.png'
    keras.utils.plot_model(
        model,
        to_file=detailed_img,
        show_shapes=True,
        show_dtype=True,
        show_layer_names=True,
        rankdir='TB',
        expand_nested=True,
        dpi=150,
        show_layer_activations=True
    )
    print(f"✓ 详细结构图已保存: {detailed_img}")
    
    # 横向版本
    horizontal_img = 'model_structure_horizontal.png'
    keras.utils.plot_model(
        model,
        to_file=horizontal_img,
        show_shapes=True,
        show_layer_names=True,
        rankdir='LR',
        dpi=150
    )
    print(f"✓ 横向布局图已保存: {horizontal_img}")
    
except Exception as e:
    print(f"⚠️ 图片生成失败: {e}")
    print("\n可能需要安装以下依赖:")
    print("  pip install pydot graphviz")
    print("  系统安装 graphviz:")
    print("    - Ubuntu/Debian: sudo apt-get install graphviz")
    print("    - macOS: brew install graphviz")
    print("    - Windows: 从 https://graphviz.org/download/ 下载安装")

# ============================================================================
# 6. 导出模型配置
# ============================================================================
print("\n" + "="*70)
print("6. 导出模型配置")
print("="*70)

# 导出为 JSON
config_file = 'model_config.json'
try:
    config = model.get_config()
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"✓ 模型配置已保存: {config_file}")
except Exception as e:
    print(f"⚠️ 配置导出失败: {e}")

# ============================================================================
# 7. 数据流测试
# ============================================================================
print("\n" + "="*70)
print("7. 数据流测试")
print("="*70)

print("\n使用示例数据测试模型:")
try:
    # 根据元数据或默认值创建测试输入
    if metadata:
        user_id = 10 if 10 < metadata.get('num_users', 1000) else 0
        item_id = 50 if 50 < metadata.get('num_items', 500) else 0
    else:
        user_id = 10
        item_id = 50
    
    test_input = [
        np.array([[user_id]]),  # user_input
        np.array([[item_id]])   # item_input
    ]
    
    print(f"测试输入:")
    print(f"  用户ID: {user_id}")
    print(f"  物品ID: {item_id}")
    
    # 预测
    prediction = model.predict(test_input, verbose=0)
    
    print(f"\n预测结果:")
    print(f"  预测评分: {prediction[0][0]:.4f}")
    
    # 逐层输出
    print(f"\n逐层输出形状:")
    for layer in model.layers:
        try:
            intermediate_model = keras.Model(
                inputs=model.input,
                outputs=layer.output
            )
            output = intermediate_model.predict(test_input, verbose=0)
            print(f"  {layer.name:30s} → {str(output.shape):20s}")
        except:
            continue
    
except Exception as e:
    print(f"⚠️ 数据流测试失败: {e}")

# ============================================================================
# 8. 层级关系树
# ============================================================================
print("\n" + "="*70)
print("8. 层级关系树状图")
print("="*70)

def print_tree_structure(model):
    """打印树状结构"""
    print(f"\n{model.name}")
    
    for i, layer in enumerate(model.layers):
        is_last = (i == len(model.layers) - 1)
        prefix = "└── " if is_last else "├── "
        
        # 获取形状信息
        try:
            shape = layer.output_shape
            if isinstance(shape, tuple) and len(shape) > 0:
                shape_str = str(shape[1:]) if shape[0] is None else str(shape)
            else:
                shape_str = str(shape)
        except:
            shape_str = "?"
        
        # 获取参数数量
        params = layer.count_params()
        params_str = f"{params:,}" if params > 0 else "0"
        
        print(f"{prefix}{layer.name} ({layer.__class__.__name__})")
        
        continuation = "    " if is_last else "│   "
        print(f"{continuation}├─ 输出: {shape_str}")
        print(f"{continuation}└─ 参数: {params_str}")

print_tree_structure(model)

# ============================================================================
# 9. ASCII 艺术可视化
# ============================================================================
print("\n" + "="*70)
print("9. ASCII 艺术可视化")
print("="*70)

def generate_ascii_viz(model):
    """生成 ASCII 艺术可视化"""
    print("\n")
    
    # 找到关键层
    embedding_layers = [l for l in model.layers if 'embedding' in l.name.lower()]
    dense_layers = [l for l in model.layers if isinstance(l, keras.layers.Dense)]
    
    # 打印输入层
    if model.inputs:
        print("     输入层")
        for inp in model.inputs:
            name = inp.name.split('/')[0]
            print(f"    [{name}]")
            print("        │")
        print("        ▼")
    
    # 打印 Embedding 层
    if embedding_layers:
        print("   ┌─────────────┐")
        for emb in embedding_layers:
            print(f"   │ {emb.name:^11s} │")
        print("   └─────────────┘")
        print("        │")
        print("        ▼")
    
    # 打印拼接层
    concat_layer = [l for l in model.layers if 'concat' in l.name.lower()]
    if concat_layer:
        print("   ┌─────────────┐")
        print("   │ Concatenate │")
        print("   └─────────────┘")
        print("        │")
        print("        ▼")
    
    # 打印 Dense 层
    for i, dense in enumerate(dense_layers[:-1], 1):  # 排除最后一层
        units = dense.units
        activation = dense.activation.__name__ if hasattr(dense.activation, '__name__') else 'linear'
        print(f"   ┌─────────────┐")
        print(f"   │Dense ({units:3d}) │")
        print(f"   │  {activation:^9s} │")
        print("   └─────────────┘")
        print("        │")
        print("        ▼")
    
    # 打印输出层
    if dense_layers:
        output_layer = dense_layers[-1]
        print("   ┌─────────────┐")
        print(f"   │   Output    │")
        print(f"   │  {output_layer.activation.__name__:^9s} │")
        print("   └─────────────┘")
        print("        │")
        print("        ▼")
        print("    预测结果")

generate_ascii_viz(model)

# ============================================================================
# 10. 总结和文件清单
# ============================================================================
print("\n" + "="*70)
print("10. 生成的文件清单")
print("="*70)

generated_files = [
    ('model_summary_output.txt', '模型结构摘要'),
    ('model_structure_basic.png', '基础结构图'),
    ('model_structure_detailed.png', '详细结构图'),
    ('model_structure_horizontal.png', '横向布局图'),
    ('model_config.json', 'JSON 配置文件'),
]

print("\n已生成的文件:")
for filename, description in generated_files:
    if os.path.exists(filename):
        size = os.path.getsize(filename)
        print(f"  ✓ {filename:40s} - {description:20s} ({size:,} bytes)")
    else:
        print(f"  ✗ {filename:40s} - {description:20s} (未生成)")

print("\n" + "="*70)
print("可视化完成! 🎉")
print("="*70)

print("""
下一步:
  1. 查看生成的图片文件 (*.png)
  2. 阅读 model_summary_output.txt 了解详细结构
  3. 使用 Netron 查看: netron recommendation_model.keras
  4. 或访问 https://netron.app 上传 .keras 文件
""")