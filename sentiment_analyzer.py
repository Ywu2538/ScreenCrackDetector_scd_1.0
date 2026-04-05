# 导入必要的库
import sys

# 安装依赖提示（首次运行时）
try:
    from snownlp import SnowNLP
except ImportError:
    print("检测到未安装 snownlp 库，正在尝试自动安装...")
    try:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "snownlp"])
        from snownlp import SnowNLP
        print("snownlp 安装成功！")
    except Exception as e:
        print(f"自动安装失败，请手动执行以下命令安装：")
        print(f"{sys.executable} -m pip install snownlp")
        sys.exit(1)

def analyze_sentiment(text):
    """
    分析文本的情感倾向
    
    参数:
        text (str): 需要分析的文本内容
    
    返回:
        dict: 包含情感得分和倾向的字典
    """
    # 空文本处理
    if not text or text.strip() == "":
        return {
            "score": 0.0,
            "sentiment": "中性",
            "message": "输入文本为空，请输入有效内容"
        }
    
    try:
        # 特殊情况处理 - 处理日常生理需求相关的表达
        positive_keywords = ["解决", "缓解", "舒服", "轻松", "满足", "好了", "完成"]
        neutral_keywords = ["洗手间", "厕所", "卫生间", "生理", "尿急", "尿频", "排便"]
        
        # 检查文本中是否包含特殊关键词
        has_positive = any(keyword in text for keyword in positive_keywords)
        has_neutral = any(keyword in text for keyword in neutral_keywords)
        
        # 创建SnowNLP对象进行分析
        s = SnowNLP(text)
        # 获取情感得分（0-1之间，越接近1越正面，越接近0越负面）
        sentiment_score = s.sentiments
        
        # 调整得分逻辑
        if has_positive and has_neutral:
            # 包含解决生理需求的表达，调整为正面
            sentiment_score = max(sentiment_score, 0.6)
        
        # 根据得分判断情感倾向
        if sentiment_score >= 0.55:
            sentiment = "正面"
        elif sentiment_score <= 0.45:
            sentiment = "负面"
        else:
            sentiment = "中性"
        
        return {
            "score": round(sentiment_score, 4),
            "sentiment": sentiment,
            "message": "分析成功"
        }
    
    except Exception as e:
        return {
            "score": 0.0,
            "sentiment": "未知",
            "message": f"分析出错: {str(e)}"
        }

def main():
    """主函数，提供交互界面"""
    print("=" * 50)
    print("      文本情感分析小工具")
    print("=" * 50)
    print("使用说明：")
    print("1. 输入需要分析的文本，按回车即可得到结果")
    print("2. 输入 'exit' 或 'quit' 退出程序")
    print("=" * 50)
    
    while True:
        # 获取用户输入
        user_input = input("\n请输入要分析的文本: ")
        
        # 退出条件
        if user_input.lower() in ["exit", "quit", "退出"]:
            print("感谢使用，程序已退出！")
            sys.exit(0)
        
        # 执行情感分析
        result = analyze_sentiment(user_input)
        
        # 输出结果
        print("\n分析结果：")
        print(f"情感得分: {result['score']} (0=负面，1=正面)")
        print(f"情感倾向: {result['sentiment']}")
        if result['message'] != "分析成功":
            print(f"提示信息: {result['message']}")

if __name__ == "__main__":
    # 启动主程序
    main()