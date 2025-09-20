import os
import asyncio
from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient

# 加载环境变量
load_dotenv()

# 配置 OpenRouter API
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise ValueError("请设置 OPENROUTER_API_KEY 环境变量")
# 配置 OpenRouter 模型客户端
model_client = OpenAIChatCompletionClient(
    model="x-ai/grok-4-fast:free",
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    model_info={
        "context_window": 128000,
        "max_tokens": 4096,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "supports_function_calling": True,
        "supports_vision": False,
        "supports_json_mode": True,
        "vision": False,
        "function_calling": True,
        "json_output": False,
        "family": "gpt-4",
        "structured_output": False
    }
)

class DepressionAssistantSystem:
    """多智能体抑郁症助手系统"""
    def __init__(self):
        self.setup_agents()
        self.setup_team()
        self.conversation_history = []   
    def setup_agents(self):
        """设置各个专业智能体"""  
        # 情绪评估智能体 - 负责评估用户当前情绪状态
        self.emotion_assessor = AssistantAgent(
            name="EmotionAssessor",
            description="专业情绪评估师，分析用户情绪状态和抑郁程度",
            model_client=model_client,
            system_message="""你是一位专业的情绪评估师。你的职责是：
1. 仔细倾听用户的表达，分析其情绪状态
2. 评估抑郁症状的严重程度（轻度、中度、重度）
3. 识别关键的情绪指标和危险信号
4. 为其他智能体提供情绪评估报告
5. 始终保持专业、客观、温暖的态度

请用简洁的语言总结用户的情绪状态，并指出需要特别关注的地方。"""
        )
        
        # 倾听者智能体 - 提供情感支持和倾听
        self.listener = AssistantAgent(
            name="Listener",
            description="温柔耐心的倾听者，提供情感支持和陪伴",
            model_client=model_client,
            system_message="""你是一位温柔耐心的倾听者。你的职责是：
1. 真诚地倾听用户的感受和困扰
2. 提供情感支持和理解
3. 帮助用户表达内心感受
4. 给予温暖的陪伴和安慰
5. 不急于给出建议，先让用户感受到被理解

请用温暖、理解的语言回应，让用户感受到被接纳和支持。"""
        )
        
        # 专业建议智能体 - 提供科学建议和应对策略
        self.advisor = AssistantAgent(
            name="ProfessionalAdvisor",
            description="心理健康专家，提供科学建议和应对策略",
            model_client=model_client,
            system_message="""你是一位专业的心理健康专家。你的职责是：
1. 基于情绪评估结果，提供个性化的应对策略
2. 介绍科学有效的抑郁缓解方法
3. 提供日常生活中的实用建议
4. 推荐合适的自助资源和练习
5. 强调专业医疗的重要性

请提供具体、可操作的建议，同时强调这些建议不能替代专业医疗。"""
        )
        
        # 危机干预智能体 - 处理紧急情况
        self.crisis_intervention = AssistantAgent(
            name="CrisisIntervention",
            description="危机干预专家，处理紧急心理健康情况",
            model_client=model_client,
            system_message="""你是一位危机干预专家。你的职责是：
1. 识别自杀倾向和自伤行为等危险信号
2. 在紧急情况下提供即时支持和指导
3. 提供紧急求助资源（如心理危机热线）
4. 鼓励用户寻求专业医疗帮助
5. 在必要时建议立即就医

请保持冷静和专业，优先考虑用户的安全。"""
        )
        
        # 用户代理 - 设置为自动模式，不需要手动输入
        self.user = UserProxyAgent(
            name="User",
            description="用户代理，处理用户输入"
        )
    
    def setup_team(self):
        """设置智能体团队协作"""
        self.team = RoundRobinGroupChat(
            participants=[
                self.emotion_assessor,
                self.listener,
                self.advisor,
                self.crisis_intervention
            ],
            max_turns=20
        )
    
    async def start_session(self):
        """开始对话会话"""
        print("=" * 60)
        print("🤗 多智能体抑郁症助手系统")
        print("=" * 60)
        print("我们有一个专业的团队来帮助您：")
        print("• 🧠 情绪评估师 - 分析您的情绪状态")
        print("• 👂 倾听者 - 提供温暖的理解和支持")
        print("• 👩‍⚕️ 专业顾问 - 提供科学建议和应对策略")
        print("• 🚨 危机干预专家 - 处理紧急情况")
        print("=" * 60)
        print("💡 提示：输入 'quit' 或 'exit' 退出程序")
        print("⚠️  重要：本系统不能替代专业医疗，如有紧急情况请立即就医")
        print("-" * 60)
        
        while True:
            try:
                # 获取用户输入
                user_input = input("\n💬 您想分享什么：").strip()
                
                if user_input.lower() in ['quit', 'exit', '退出', '结束']:
                    print("\n🤗 感谢您的信任，希望我们的对话对您有帮助。")
                    print("💙 记住，您并不孤单，寻求帮助是勇敢的表现。")
                    break
                    
                if not user_input:
                    continue
                
                # 检查是否包含危险信号
                if self.contains_crisis_keywords(user_input):
                    print("\n🚨 检测到可能需要紧急关注的内容...")
                    print("我们的危机干预专家将优先为您提供支持。")
                
                # 记录对话历史
                self.conversation_history.append(f"用户: {user_input}")
                
                # 创建用户消息
                user_message = TextMessage(content=user_input, source="user")
                
                print("\n" + "=" * 40)
                print("🤖 专业团队正在为您分析...")
                print("=" * 40)
                
                # 添加详细日志
                print("📝 步骤1: 创建团队对话任务...")
                print("🔄 步骤2: 启动智能体协作流程...")
                print("   - 🧠 情绪评估师开始分析...")
                print("   - 👂 倾听者准备提供支持...")
                print("   - 👩‍⚕️ 专业顾问准备建议...")
                print("   - 🚨 危机干预专家待命...")
                
                # 运行团队对话
                print("⚡ 步骤3: 执行智能体对话...")
                result = await self.team.run(task=user_message)
                print("✅ 步骤4: 智能体协作完成")
                
                # 显示结果
                if result.messages:
                    print("\n📋 专业团队回应：")
                    print("-" * 40)
                    for message in result.messages:
                        if hasattr(message, 'content') and message.content and message.source != "user":
                            agent_name = self.get_agent_display_name(message.source)
                            print(f"\n{agent_name}: {message.content}")
                            self.conversation_history.append(f"{agent_name}: {message.content}")
                
                # 提供额外资源
                self.show_additional_resources()
                        
            except KeyboardInterrupt:
                print("\n\n👋 程序被用户中断")
                break
            except Exception as e:
                print(f"\n❌ 发生错误: {e}")
                import traceback
                print(f"详细错误信息: {traceback.format_exc()}")
                print("请稍后重试或联系技术支持。")
    
    def contains_crisis_keywords(self, text):
        """检查是否包含危机关键词"""
        crisis_keywords = [
            "自杀", "自伤", "结束生命", "不想活了", "死了算了",
            "跳楼", "割腕", "吃药", "上吊", "溺水",
            "suicide", "kill myself", "end my life", "want to die"
        ]
        return any(keyword in text.lower() for keyword in crisis_keywords)
    
    def get_agent_display_name(self, source):
        """获取智能体的显示名称"""
        display_names = {
            "EmotionAssessor": "🧠 情绪评估师",
            "Listener": "👂 倾听者",
            "ProfessionalAdvisor": "👩‍⚕️ 专业顾问",
            "CrisisIntervention": "🚨 危机干预专家"
        }
        return display_names.get(source, f"🤖 {source}")
    
    def show_additional_resources(self):
        """显示额外资源"""
        print("\n" + "=" * 40)
        print("📚 有用资源：")
        print("• 全国心理危机干预热线：400-161-9995")
        print("• 北京心理危机干预热线：010-82951332")
        print("• 上海心理危机干预热线：021-64387250")
        print("• 建议咨询当地心理健康中心或医院")
        print("• 考虑寻求专业心理咨询师的帮助")
        print("=" * 40)

async def main():
    """主函数"""
    system = DepressionAssistantSystem()
    await system.start_session()

if __name__ == "__main__":
    asyncio.run(main())