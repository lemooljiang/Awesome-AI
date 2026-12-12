# <center> Deep Agents </center>

<!-- TOC -->

- [<center> Deep Agents </center>](#center-deep-agents-center)
  - [下载与资源](#下载与资源)
  - [简介](#简介)
  - [优点](#优点)
  - [核心功能](#核心功能)
  - [安装](#安装)
  - [快速开始](#快速开始)
  - [自定义工具](#自定义工具)
  - [网络搜索](#网络搜索)
  - [深度研究助手](#深度研究助手)
  - [子Agent](#子agent)
  - [虚拟文件系统](#虚拟文件系统)
  - [CompositeBackend](#compositebackend)
  - [流式处理stream](#流式处理stream)
  - [监听多个流式](#监听多个流式)
  - [集成skills](#集成skills)
  - [文件权限](#文件权限)
  - [记忆分类](#记忆分类)
  - [checkpointer](#checkpointer)
  - [MongoDBSaver](#mongodbsaver)
  - [统计token用量](#统计token用量)
  - [DaytonaSandbox](#daytonasandbox)
  - [沙箱与本地文件结合](#沙箱与本地文件结合)
  - [AIOSandboxBackend](#aiosandboxbackend)
  - [python_repl](#python_repl)

<!-- /TOC -->


## 下载与资源
[官网 |](https://www.langchain.com/deep-agents)
[文档 |](https://docs.langchain.com/oss/python/deepagents/overview) 
[Github |](https://github.com/langchain-ai/deepagents)
[中文手册 |](https://langchain-doc.cn/v1/python/deepagents/overview.html)
[Deep Agents CLI |](https://docs.langchain.com/oss/python/deepagents/cli/overview)
[案例 |](https://github.com/langchain-ai/deepagents/tree/main/examples)
[Deep Agents 实战 |](https://github.com/datawhalechina/deepagents-in-action)
[DeepAgents Book |](https://github.com/lingxingAI/deepagents-book)


## 简介
Deep Agents 是一个基于 LangChain 代理核心构建模块构建的独立库。它使用 LangGraph 运行时来实现持久化执行、流式处理、人机协同等特性。它内置了任务规划、上下文管理的文件系统、子智能体生成以及长期记忆功能。可以用来任何任务，包括复杂的多步骤任务。

它是一个独立的库，用于构建能够处理复杂、多步骤任务的Agent，具备规划能力、用于上下文管理的文件系统以及派生子Agent的能力。


![deepagent21.jpg](https://img.ilark.io/img/202601/1775911017965-0r218.jpg)

![deepagents.jpg](https://img.ilark.io/img/202601/1795399891917-ryn8w.jpg)

![deepagent22.jpg](https://img.ilark.io/img/202601/1775911073474-xa8nc.jpg)

## 优点
- 处理需要规划和分解的复杂、多步骤任务
- 通过文件系统工具管理大量上下文
- 将工作委托给专门的子Agent以实现上下文隔离
- 在对话和线程之间持久化内存

## 核心功能
- 规划和任务分解
深度Agent包含一个内置的 write_todos 工具，使Agent能够将复杂任务分解为离散的步骤，跟踪进度，并在新信息出现时调整计划。

- 上下文管理
文件系统工具（ls、read_file、write_file、edit_file）允许Agent将大量上下文卸载到内存中，防止上下文窗口溢出，并能够处理可变长度的工具结果。
- 子Agent派生
内置的 task 工具使Agent能够为上下文隔离派生专门的子Agent。这可以保持主Agent的上下文清洁，同时仍能深入处理特定的子任务。
- 长期记忆
使用 LangGraph 的 Store 扩展Agent，使其具有跨线程的持久内存。Agent可以从以前的对话中保存和检索信息。

## 安装
```py
1. 初始化项目
uv init deepdemo
cd deepdemo
2. 创建虚拟环境
uv venv  #创建默认的 .venv 环境
3. 安装包
uv add deepagents  # 0.7.29   0.7.44
# langchain-openai python-dotenv
```

## 快速开始
```py
from langchain_openai import ChatOpenAI
from deepagents import create_deep_agent

# gpt-6-luna gpt-6.2-sol / deepseek-flash / gemini-3.8-flash 、 claude-haiku-5.5 这些模型接口都一致
llm = ChatOpenAI(model="gpt-6-luna", api_key=bai_api_key, base_url=baiBaseURL)

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_deep_agent(
    model=llm,                             # 模型实例或字符串
    tools=[get_weather],                   # 自定义工具列表
    system_prompt="You are a helpful assistant",  # 系统提示词
)

# Run the agent
result = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather in sf"}]}
)
print(result["messages"][-1].content)
```

## 自定义工具
Deep Agents 的工具定义非常简单——一个普通的 Python 函数就是一个工具。Agent 通过函数的签名（参数名和类型标注）和 docstring 来理解这个工具能做什么。
```py
def internet_search(
    query: str,                          # 1. 参数名 + 类型标注
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
) -> dict:                               # 2. 返回类型
    """Run a web search for the given query."""  # 3. Docstring
    # 实际的工具逻辑
    return tavily_client.search(query, max_results=max_results, topic=topic)
```
工具定义的三要素:
1. 参数类型标注	告诉 Agent 每个参数该传什么类型	没有类型标注，Agent 可能传入错误类型
2. Docstring	告诉 Agent 这个工具的用途	没有 docstring，Agent 不知道何时该使用这个工具
3. 默认值	标记哪些参数是可选的	Agent 只需要填必需参数，减少出错概率

## 网络搜索
添加搜索功能有两种方法：1. 直接利用模型自带的搜索功能， 2. Tavily search等搜索工具。
1. Google、OpenAI 和 Anthropic 提供了内置的 Web 搜索工具，这些工具在服务器端运行：无需额外的软件包或 API 密钥。将提供商工具字典直接传递给 create_deep_agent 函数。
```py
from deepagents import create_deep_agent

# OpenAI 的内置网络搜索功能——无需额外安装或 API 密钥
internet_search = {"type": "web_search"}
agent = create_deep_agent(
    model="openai:gpt-5.5",
    tools=[internet_search],
    system_prompt=research_instructions,
)
```

2. Tavily search
```py
from tavily import TavilyClient

tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """Run a web search"""
    return tavily_client.search(
        query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )
```


## 深度研究助手
```py
from dotenv import dotenv_values
from langchain_openai import ChatOpenAI
from typing import Literal
from deepagents import create_deep_agent
import  requests, json


env_vars = dotenv_values('.env')
OPENAI_KEY = env_vars['OPENAI_API_KEY'] 
OPENAI_BASE_URL = env_vars['OPENAI_API_BASE'] 
SERPER_KEY = env_vars['SERPER_KEY'] 

llm = ChatOpenAI(model="gpt-4o-mini", api_key=OPENAI_KEY,base_url=OPENAI_BASE_URL)

def internet_search(query):
    """Get real-time Internet information"""
    url = "https://google.serper.dev/search"
    payload = json.dumps({
      "q": query,
      "num": 1,
    })
    headers = {
      'X-API-KEY': SERPER_KEY,
      'Content-Type': 'application/json'
    }
    
    response = requests.post(url, headers=headers, data=payload)
    data = json.loads(response.text)
    print(668,"fetch_real_time_info", data)
    if 'organic' in data:
        return json.dumps(data['organic'],  ensure_ascii=False) 
    else:
        return json.dumps({"error": "No organic results found"},  ensure_ascii=False) 


# System prompt to steer the agent to be an expert researcher
research_instructions = """You are an expert researcher. Your job is to conduct thorough research and then write a polished report.

You have access to an internet search tool as your primary means of gathering information.

## `internet_search`

Use this to run an internet search for a given query. You can specify the max number of results to return, the topic, and whether raw content should be included.
"""

agent = create_deep_agent(model=llm, tools=[internet_search], system_prompt=research_instructions)

result = agent.invoke({"messages": [{"role": "user", "content": "what is langgraph?"}]})

# Print the agent's response
print(111, result["messages"][-1].content)
```

## 子Agent
DeepAgents支持创建子智能体分摊任务，可通过 subagents 参数自定义配置。子智能体适合隔离上下文、精简主智能体环境，或是配置专属指令的场景。
就像老板 员工的关系一样。
```py
from deepagents import create_deep_agent, SubAgent

subagent = SubAgent(
    name="DeepAgents 技术架构调研",
    description="非常了解 DeepAgents 的技术架构，熟悉三个竞品，能够独立完成 DeepAgents 的技术架构调研任务。",
    system_prompt="你是一个非常了解 DeepAgents 的技术架构，熟悉三个竞品的助手，能够独立完成 DeepAgents 的技术架构调研任务。"
)

agent = create_deep_agent(
    model="deepseek:deepseek-v4-flash",
    system_prompt="You are a helpful assistant",
    subagents=[subagent]
)

# Run the agent
res = agent.invoke(
    {"messages": [{"role": "user", "content": "帮我调研 DeepAgents 的技术架构，对比三个竞品，写一份 3000 字的分析报告。"}]}
)

# subagents具体定义，根据任务特点选择合适的模型：
subagents = [
    {
        "name": "quick-lookup",
        "description": "快速查询简单事实",
        "tools": [internet_search],
        "model": ChatOpenAI(  # 轻量快速模型
            model="Qwen/Qwen2.5-7B-Instruct",
            api_key=os.environ["SILICONFLOW_API_KEY"],
            base_url="https://api.siliconflow.cn/v1",
        ),
        "system_prompt": "快速查找并返回简洁答案。",
    },
    {
        "name": "deep-analyst",
        "description": "执行需要深入推理的复杂分析任务",
        "tools": [internet_search, statistical_analysis],
        "model": ChatOpenAI(  # 强推理模型
            model="zai-org/GLM-5.2",
            api_key=os.environ["SILICONFLOW_API_KEY"],
            base_url="https://api.siliconflow.cn/v1",
        ),
        "system_prompt": "深入分析并提供详细的推理过程。",
    },
]
```

## 虚拟文件系统
虚拟文件系统(Backends) — Deep Agents 的 Context Engineering 核心。它提供了一整套文件操作工具。Agent 可以像人类一样操作文件系统，按需读取、结构化存储、搜索定位。

Deep Agents 当前提供 7 个内置文件工具，ls、read_file、write_file、edit_file、delete、glob 和 grep 等工具。下图展示了最初的六类核心读写与搜索能力，当前版本还加入了 delete。

![虚拟文件系统](https://datawhalechina.github.io/deepagents-in-action/imgs/07-infographic-six-tools.png)

![Backend](https://datawhalechina.github.io/deepagents-in-action/imgs/09-comparison-backends.png)

"虚拟文件系统"是一个抽象概念。具体的文件存到哪里，由后端（Backend）决定。
1. StateBackend（默认）：临时存储
默认就是 StateBackend，不需要显式指定。文件存在 LangGraph 的 Agent State 中。特点：
- 同一个对话线程内持久化（多轮对话不丢失）
- 对话结束后丢失（换一个 thread 就没了）
- 主 Agent 和子 Agent 共享文件
适合场景：大多数情况下的默认选择，Agent 的”草稿纸”。
```py
from deepagents import create_deep_agent
from deepagents.backends import StateBackend

# By default we provide a StateBackend
agent = create_deep_agent(model="openai:gpt-5.5")

# Under the hood, it looks like
agent2 = create_deep_agent(
    model="openai:gpt-5.5",
    backend=StateBackend(),
)
```

2. FilesystemBackend：本地磁盘
```py
from deepagents.backends import FilesystemBackend

agent = create_deep_agent(
    model=model,
    backend=FilesystemBackend(root_dir=".", virtual_mode=True)
)
```
文件直接读写本地文件系统。特点：
- root_dir 指定 Agent 可访问的根目录；相对路径会被解析为绝对路径（Path(root_dir).resolve()），"." 即当前工作目录。
- virtual_mode=True 启用路径沙箱（阻止 ..、~ 及越界的绝对路径），强烈建议开启。
  若为默认的 virtual_mode=False，即使设了 root_dir 也不提供任何越界保护.。
- 文件修改是永久的、不可逆的
适合场景：本地开发 CLI（编程助手）、CI/CD 流水线。

3. LocalShellBackend：本地 Shell 执行
```py
from deepagents.backends import LocalShellBackend

agent = create_deep_agent(
    model=model,
    backend=LocalShellBackend(root_dir=".", virtual_mode=True, env={"PATH": "/usr/bin:/bin"})
)
```
LocalShellBackend 是 FilesystemBackend 的扩展，在文件系统工具之外额外提供 execute 工具，可直接在宿主机运行 Shell 命令。特点：
- 命令通过 subprocess.run(shell=True) 执行，无任何沙箱隔离
- 支持 timeout（默认 120 秒）、max_output_bytes（默认 100,000）、env 等参数
- root_dir 作为命令的工作目录，但命令可访问系统上任意路径
适合场景：本地开发环境的编程助手、你完全信任 Agent 行为的个人开发机。
⚠️ 极高风险警告：Agent 可执行任意 Shell 命令，包括删除文件、外传数据、消耗资源。绝对不要在生产环境或多用户系统中使用。 沙箱后端是生产环境的安全替代方案。

4. StoreBackend：跨会话持久化
```py
from langgraph.store.memory import InMemoryStore
from deepagents.backends import StoreBackend

agent = create_deep_agent(
    model=model,
    backend=StoreBackend(
        namespace=lambda rt: (rt.server_info.user.identity,),  # 按用户隔离数据
    ),
    store=InMemoryStore()  # 开发用；部署到 LangSmith 时可省略，平台自动提供
)
```
文件存在 LangGraph 的 Store 中。特点：
- 跨线程持久化——不同对话都能访问同一份文件
- namespace 参数控制数据隔离：lambda rt: (rt.server_info.user.identity,) 按用户隔离，防止数据混用
- 开发用 InMemoryStore，部署到 LangSmith 时省略 store 参数（平台自动配置）
适合场景：长期记忆、跨会话的用户偏好、累积的知识库。

5. CompositeBackend：混合路由
不同路径走不同后端
```py
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from langgraph.store.memory import InMemoryStore

agent = create_deep_agent(
    model=model,
    backend=CompositeBackend(
        default=StateBackend(),            # 默认：临时存储
        routes={
            "/memories/": StoreBackend(
                namespace=lambda rt: (rt.server_info.user.identity,),
            ),
        }
    ),
    store=InMemoryStore()
)
```
- Agent 写入 /workspace/plan.md → StateBackend（临时）
- Agent 写入 /memories/preferences.txt → StoreBackend（持久化，按用户隔离）
- ls、glob、grep 自动聚合所有后端的结果，路径前缀保留
这种设计让 Agent 既有快速的”草稿纸”（State），又有持久的”记忆库”（Store），通过路径前缀自然隔离。

6. 沙箱后端：安全代码执行
沙箱的本质是一套隔离的安全环境，像一个封闭盒子。程序只允许在盒子内运行，不能随意访问盒子外面的内容。在这种情况下，就算盒子内的程序中毒、乱改数据，破坏力也会被锁在沙箱里，盒子外完全不受影响。 

当使用沙箱后端（Modal、Daytona、Runloop 等）时，除了文件系统工具外，Agent 还会获得一个额外的 execute 工具，可以在隔离环境中执行 Shell 命令
```py
# 沙箱后端自动提供 execute 工具
agent = create_deep_agent(
    model=model,
    backend=sandbox  # 沙箱实例
)
```

## CompositeBackend
混合路由，不同路径路由到不同后端。

Deep Agents 将记忆作为一等公民——Agent 以文件形式读写记忆，用Backend控制这些文件存储在哪里。整个流程分三步：
1. 准备存储与文件：配置 Backend 和 Store，并预置需要加载的记忆文件
2. 加载记忆：memory = 指定已有文件的路径，内容进入系统提示词；skills = 指定包含 Skill 子目录的目录，先注入元数据，正文由Agent按需读取
3. 更新记忆（可选）：通过提示词约定何时写入、写到哪个文件，再由Agent调用 edit_file 等工具更新，供后续对话使用
最常见的两种模式：Agent 级记忆（所有用户共享）和用户级记忆（按用户隔离）。

StoreBackend 通过 namespace 区分不同用户、Agent 或组织的数据。
```py
from dataclasses import dataclass
from uuid import uuid4
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from deepagents.backends.utils import create_file_data
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

@dataclass
class UserContext:
    user_id: str

store = InMemoryStore()
user = UserContext(user_id="user-123")
namespace = (user.user_id, "memories")
memory_path = "/memories/preferences.md"

# 先创建文件；CompositeBackend 会去掉 /memories/ 路由前缀。
# 这是新 Store 的首次初始化；已有 Store 应先检查文件，避免覆盖旧偏好。
store.put(namespace, "/preferences.md", create_file_data("# 用户偏好\n暂无记录。"))

agent = create_deep_agent(
    model=model,
    context_schema=UserContext,
    store=store,
    checkpointer=InMemorySaver(),
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/memories/": StoreBackend(
                namespace=lambda rt: (rt.context.user_id, "memories"),
            ),
        },
    ),
    memory=[memory_path],
    system_prompt=(
        f"当用户明确要求记住偏好时，先读取 {memory_path}，再用 edit_file 更新它。"
        "逐字保存用户给出的偏好条目，保留其他已有偏好，不要另建偏好文件。"
        "只有工具写入成功后，才告知用户已记住。"
    ),
)

# 对话 1：保存用户偏好
agent.invoke(
    {"messages": [{"role": "user", "content": "记住我的偏好：代码注释用中文，变量名用英文"}]},
    context=user,
    config={"configurable": {"thread_id": str(uuid4())}},
)

# 从 Store 核对写入结果，不能只看模型是否回复“已记住”。
saved = store.get(namespace, "/preferences.md")
assert saved is not None, "偏好文件未保存，请检查工具调用"
content = saved.value["content"]
print("保存后的偏好：", content)
assert "代码注释用中文" in content and "变量名用英文" in content, "偏好未按约定写入，请检查 trace"

# 对话 2（全新的对话！）：读取之前保存的偏好
result = agent.invoke(
    {"messages": [{"role": "user", "content": "帮我写一个排序函数"}]},
    context=user,
    config={"configurable": {"thread_id": str(uuid4())}},
)
print(result["messages"][-1].content)
```


## 流式处理stream
DeepAgents 基于 LangGraph 的流式处理基础设施构建，并为子代理流提供了原生支持。当DeepAgents将任务委托给子代理时，您可以独立流式传输来自每个子代理的更新——实时跟踪进度、LLM 令牌以及工具调用。
```py
agent = create_deep_agent( 
    model=llm, 
    tools=[internet_search],
    system_prompt=research_instructions, 
    # checkpointer=checkpointer
)
inputs = {"messages": [{"role": "user", "content": "岳阳天气如何？"}]}
# 循环获取块
chunks = agent.stream(inputs, stream_mode="messages", config=config)
for msg_chunk, metadata in chunks:
    if msg_chunk.content:
        yield msg_chunk.content
```
几点说明：
- 外层用 for chunk in stream: 循环遍历流式输出，逐个获取 chunk。
- 注释总结了 chunk 的四种状态：模型决定调用工具、决定调用 subagent、实际调用工具、模型返回最终结果。
- 每个 chunk 是一个字典，key 对应不同来源（model / tools 等），value 是返回的具体内容和方向。
- 最后通过 print(chunk) 打印每个分块，便于调试观察流式返回过程。


## 监听多个流式
同时监听"messages", "updates"两种方式
```py
for chunk in agent.stream(
    inputs,
    stream_mode=["messages", "updates"],
    version="v2",
):
    if chunk["type"] == "messages":
        token, metadata = chunk["data"]
        print(125, "token", token.content)
        
    elif chunk["type"] == "updates":
        for source, update in chunk["data"].items():
            print(235, "update", update)
```

## 集成skills
在 Deep Agents 中引入 Anthropic Skills 非常简单，因为 Deep Agents 原生支持 Agent Skills 规范（由 Anthropic 提出并开源的标准）。你不需要任何适配层，直接把符合规范的 Skill 目录传给 create_deep_agent 即可。
```py
my_project/
└── skillsRepo
    └── skills/
        └── pptx/
            ├── SKILL.md    # 技能的核心说明与工作流定义
            └── scripts     # 该技能配套使用的辅助脚本
└── main.py 

from dotenv import dotenv_values
from langchain_openai import ChatOpenAI
from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend

env_vars = dotenv_values('.env')
OPENAI_KEY = env_vars['OPENAI_API_KEY'] 
OPENAI_BASE_URL = env_vars['OPENAI_API_BASE'] 

llm = ChatOpenAI(model="gpt-6-luna", api_key=OPENAI_KEY, base_url=OPENAI_BASE_URL)
# 创建后端（从本地文件系统加载 skills）
backend = FilesystemBackend(root_dir="./skillsRepo", virtual_mode=True) 
agent = create_deep_agent(model=llm, backend=backend, skills=["./skills"]) 
# 指向skills目录，或直接指定 ./skills/pptx/ 

result = agent.invoke({"messages": [{"role": "user", "content": "有哪些skills"}]})
print(111, result["messages"][-1].content)

# 使用某个技能
# 直接在发给 agent.invoke 的用户输入中显式指定技能名称
# Use the **my-skill** skill to [具体任务描述].
"content": "请使用 time-query 技能帮我查询一下当前的精确时间。"
或者： "content": "/xiaohongshu 介绍一下你的技能"

# 或者直接在传给 skills 参数时，把路径精确写到该 Skill 的子目录，从而实现“单独指定”
# 假设目录结构为 /skills/python-testing/SKILL.md
# 单独指定目录很多时候读取不到技能skill!!
agent = create_deep_agent(
    model="google_genai:gemini-3.6-flash",
    skills=["/skills/python-testing/"],  # 仅引入这一个单独的 skill
)
```

## 文件权限
文件系统让 Agent 能把上下文写进文件，也把真实的副作用带进运行时。权限配置要明确三件事：可以执行的操作、可以访问的路径，以及必须由人确认的动作。使用 FilesystemPermission 把这些边界写成可审查的声明式规则。
```py
from deepagents import create_deep_agent, FilesystemPermission
from deepagents.backends.filesystem import FilesystemBackend

backend = FilesystemBackend(root_dir="./skillsRepo", virtual_mode=True) 
agent = create_deep_agent(
    model=llm, 
    backend=backend, 
    skills=["/skills/frontend-design"],
    permissions=[
        FilesystemPermission(
            operations=["read"],         
            paths=["/skills/**"],     
            mode="allow"   
        ),
        FilesystemPermission(
            operations=["read", "write"], 
            paths=["/output/**"],     
            mode="allow"     
        ),
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/**"],
            mode="deny",            
        ),
    ]
)

`/skills/`文件夹是只读， `/output/`是可以读写，再上一级目录`/`则不可读写！`virtual_mode=True`这种模式下Agent不可越界。
```

## 记忆分类
![](https://datawhalechina.github.io/deepagents-in-action/imgs/26-comparison-memory-types.png)

- 短期记忆：Thread-scoped
在第 3 章我们学过，默认的 StateBackend 将文件存在 LangGraph 的 Agent State 中。这是一种短期记忆：
    同一个对话线程（thread）内持久化
    多轮对话不丢失（通过 Checkpointer 机制）
    按 thread_id 隔离——新线程不能读取旧线程的 State 文件；只要 Checkpointer 仍保存旧线程状态，返回旧线程仍可读取
这就像给每段对话分配一张工作桌：新线程有自己的桌面；只要旧线程的状态还在，回到旧桌仍能找到之前的文件。

- 长期记忆：Cross-thread
有些信息需要在不同对话间保留：
    用户的偏好设置（“我喜欢简洁的代码风格”）
    项目的背景知识（“我们用 React + TypeScript”）
    累积的研究成果（多次对话中逐渐收集的资料）
    Agent 从反馈中学到的改进指令
这些信息不应该随着对话结束而消失。这就是长期记忆——它需要一种能跨线程持久化的存储方式。

## checkpointer
Deep Agents可以直接复用LangGraph中的长短期记忆，也就是memory 和 store。这部分可以参考[LangGraph](./LangGraph.md)文档。
```py
from langgraph.checkpoint.memory import InMemorySaver 
from langchain_core.messages import message_to_dict 

checkpointer = InMemorySaver()

agent = create_deep_agent(
    model=model,
    checkpointer=checkpointer
)

# 同一个 thread_id 内，Agent 记得之前的对话
config = {"configurable": {"thread_id": "conversation-001"}}
agent.invoke({"messages": [{"role": "user", "content": "我叫张三"}]}, config=config)
agent.invoke({"messages": [{"role": "user", "content": "我叫什么名字？"}]}, config=config)
# Agent 能回答"你叫张三"

# 换一个 thread_id，Agent 不记得了
config2 = {"configurable": {"thread_id": "conversation-002"}}
agent.invoke({"messages": [{"role": "user", "content": "我叫什么名字？"}]}, config=config2)
# Agent 不知道你是谁

# 查询历史，遍历该线程的所有历史状态
try:
    snapshots = agent.get_state_history(config)
    temp = next(snapshots)
    chats = temp.values['messages']
    serialized_messages = [message_to_dict(chat) for chat in chats]
    return jsonify(serialized_messages), 200
except Exception as e:
    return "error", 500
```

## MongoDBSaver
生产环境下应使用MongoDB作为checkpoint，保存一个线程内的所有历史状态，也就是整个会话的历史。
```py
uv add langgraph-checkpoint-mongodb

from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient

# 连接数据库
mongouri = f'mongodb://{username}:{password}@localhost:27017/graph?authSource=admin'
mongo_client = MongoClient(mongouri)
collection = mongo_client["graph"]["chatdbs"]   # 库名["graph"] + 集合名["chatdbs"]
checkpointer = MongoDBSaver(collection) 

# 构建agent
agent = create_deep_agent( 
    model=llm, 
    tools=[internet_search],
    system_prompt=research_instructions, 
    checkpointer=checkpointer
)
# 调用agent, 传入config（thread_id）即可，checkpointer会自动保存每步的历史
config = {"configurable": {"thread_id": "4866551d-77c2-45fb-a33e-0c95da3b734e"}} 
inputs = {"messages": [{"role": "user", "content": "hello"}]}
chunks = agent.stream(inputs, stream_mode="messages", config=config)


# 查找历史
from flask import Blueprint, jsonify, request, current_app
from langchain_core.messages import message_to_dict

db = MongoClient(mongouri)
collection = db["chatdbs"]
checkpointer = MongoDBSaver(collection)

agent = create_deep_agent( 
    model=llm,
    checkpointer=checkpointer
)

config = {"configurable": {"thread_id": "4866551d-77c2-45fb-a33e-0c95da3b734e"}}
# 遍历该线程的所有历史状态 
snapshots = agent.get_state_history(config)
try:
    temp = next(snapshots)
    chats = temp.values['messages']

    # 将每条消息转换为字典
    serialized_messages = [message_to_dict(chat) for chat in chats]
    return jsonify(serialized_messages), 200

except Exception as e:
    print(44, "error", e)
    return jsonify({"error": "Something went wrong!"}), 500
```



## 统计token用量
[参考](https://docs.langchain.com/oss/python/langchain/models#callback-handler)

`UsageMetadataCallbackHandler` 是 **langchain-core** 提供的通用 Token 用量回调。

作用：自动收集、聚合所有支持 `AIMessage.usage_metadata` 的聊天模型返回的 token 消耗，**跨厂商通用**（OpenAI、Anthropic、兼容 usage_metadata 的本地 / 第三方模型都能用），不内置计价，只统计 token 数字；和老的 `get_openai_callback`（只支持 OpenAI、带成本）区分开LangChain。
```py
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import UsageMetadataCallbackHandler

model_1 = init_chat_model(model="gpt-6-luna")
model_2 = init_chat_model(model="claude-haiku-4-5-20251001")

callback = UsageMetadataCallbackHandler()
result_1 = model_1.invoke("Hello", config={"callbacks": [callback]})
result_2 = model_2.invoke("Hello", config={"callbacks": [callback]})
print(callback.usage_metadata)
////
{
    'gpt-6-luna': {
        'input_tokens': 8,
        'output_tokens': 10,
        'total_tokens': 18,
        'input_token_details': {'audio': 0, 'cache_read': 0},
        'output_token_details': {'audio': 0, 'reasoning': 0}
    },
    'claude-haiku-4-5-20251001': {
        'input_tokens': 8,
        'output_tokens': 21,
        'total_tokens': 29,
        'input_token_details': {'cache_read': 0, 'cache_creation': 0}
    }
}
```

## DaytonaSandbox
[官网](https://www.daytona.io/)
[参考](https://docs.langchain.com/oss/python/integrations/sandboxes/daytona)

```py
uv add langchain-daytona (daytona)

eg1:
from daytona import Daytona, DaytonaConfig
from langchain_daytona import DaytonaSandbox

sandbox = Daytona(DaytonaConfig(api_key=DAYTONA_API_KEY)).create()
backend = DaytonaSandbox(sandbox=sandbox)

result = backend.execute("echo hello")
print(result.output)
# 远程资源会持续消耗配额或费用；无论成功失败都清理。
sandbox.stop()

eg2，与deepagents集成
from langchain_anthropic import ChatAnthropic
from deepagents import create_deep_agent

agent = create_deep_agent(
    model=ChatAnthropic(model="claude-sonnet-4-6"),
    system_prompt="You are a coding assistant with sandbox access.",
    backend=backend,
)

result = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "Create a hello world Python script and run it"}
        ]
    }
)
print(663, result["messages"][-1].content)
sandbox.stop()
```

## 沙箱与本地文件结合
用 CompositeBackend 将 /skills/ 前缀路由到本地 FilesystemBackend，其余文件与命令执行默认走 DaytonaSandbox

```py
from langchain_openai import ChatOpenAI
from deepagents import create_deep_agent, FilesystemPermission
from deepagents.backends import CompositeBackend, FilesystemBackend
from daytona import Daytona, DaytonaConfig
from langchain_daytona import DaytonaSandbox

# 设置模型
llm = ChatOpenAI(model="gpt-6-luna", api_key=api_key, base_url=BaseURL)

# 配置沙箱
config = DaytonaConfig(api_key=DAYTONA_API_KEY)
daytona = Daytona(config)
sandbox = daytona.create()
sandboxBackend = DaytonaSandbox(sandbox=sandbox)

# 设置文件后端
skillBackend = FilesystemBackend(root_dir="./skillsRepo", virtual_mode=True)

agent = create_deep_agent( 
    model=llm, 
    backend=CompositeBackend(
        default=sandboxBackend,
        routes={
            "/skills/": skillBackend
        },
    ),
    skills=["/skills/"]
) 
result = agent.invoke(
    {"messages": [{"role": "user", "content": "/frontend-design 简介下这个技能"}]}
)
print(125, result["messages"][-1].content)

# 关闭沙箱
sandbox.stop()

#前缀匹配与路径规范：CompositeBackend 按路径前缀把文件操作分发给对应子后端，未匹配的路径走 default（即 DaytonaSandbox）。routes 中的键（如 "/skills/"）与 skills=["/skills/"] 的路径约定要保持一致。
```


## AIOSandboxBackend
[deepagents-integration](https://github.com/agent-infra/sandbox/tree/main/examples/langgraph-deepagents-integration)

```py
uv add agent-sandbox
# pip install agent-sandbox

from agent_sandbox import Sandbox
from deepagents import create_deep_agent
from langchain_openai import ChatOpenAI
from aioBackend import AIOSandboxBackend  #deepagents-integration集成文件

# 设置模型
llm = ChatOpenAI(model="gpt-6-luna", api_key=bai_api_key, base_url=baiBaseURL)

def main():
    client = Sandbox(
        base_url="http://localhost:8080",
        headers={"X-AIO-API-Key": "your-secret-key"}
    )

    with AIOSandboxBackend(client) as backend:
        agent = create_deep_agent(
            model=llm,
            backend=backend,
            skills=["/home/gem/workspace/skills"]  #沙箱里文件的路径
        )
        for chunk in agent.stream(
            {"messages": [{"role": "user", "content": "您有哪些技能(skills)"}]},
            stream_mode="values"
        ):
            if "messages" in chunk:
                chunk["messages"][-1].pretty_print()


if __name__ == "__main__":
    main()


# agent的异步调用， `AIOSandboxBackend` 原版本不会发生错误
async for chunk in agent.astream(
    {"messages": [{"role": "user", "content": "您有哪些技能(skills)"}]},
    stream_mode="values"
):
    if "messages" in chunk:
        chunk["messages"][-1].pretty_print()


eg2: 改用ExitStack的写法
from contextlib import ExitStack
stack = ExitStack()
try:
    backend = stack.enter_context(AIOSandboxBackend(client))
    agent = create_deep_agent(model=llm, backend=backend, skills=["/home/gem/workspace/skills"])
    # 业务逻辑
finally:
    stack.close()  # 最后手动释放所有入栈的上下文

注意：MongoDBSaver不能传入stack， TypeError: 'langgraph.checkpoint.mongodb.saver.MongoDBSaver' object does not support the context manager protocol
```

## python_repl
专用 Python REPL 工具（提供持久变量状态的交互执行）：AIO Sandbox 本身内置了 Jupyter Kernel 代码执行接口；将其封装为 LangChain @tool 传给 create_deep_agent(tools=[...])，这样 Agent 既能像写脚本一样跑命令，也能像用 Jupyter 一样跨轮次保留变量与计算状态。

```py
# return sandbox.jupyter.execute_code(code=code).data
# return sandbox.nodejs.execute_nodejs_code(code=code).data

from langchain_core.tools import tool
from agent_sandbox import Sandbox

@tool
def python_repl(code: str) -> str:
    """Execute Python code in an isolated AIO Sandbox Jupyter kernel; variables and state are preserved within the session."""
    client = Sandbox(
        base_url="http://localhost:8080",
        headers={"X-AIO-API-Key": "your-secret-key"}
    return client.jupyter.execute_code(code=code).data
```