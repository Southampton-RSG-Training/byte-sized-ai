---
title: "How Generative AI Works"
teaching: 45 # teaching time in minutes
exercises: 0 # exercise time in minutes
---

:::::::::::::::::::::::::::::::::::::: questions

- How do AI, machine learning, deep learning, generative AI and LLMs relate to each other?
- What is a large language model and how is it trained?
- What happens between submitting a prompt and receiving a reply?
- What components make up popular AI systems such as chatbots and agents?

::::::::::::::::::::::::::::::::::::::::::::::::

::::::::::::::::::::::::::::::::::::: objectives

- Describe how AI, machine learning, deep learning, generative AI and LLMs relate to each other
- Explain the stages by which an LLM is trained
- Describe what happens between submitting a prompt to an LLM and receiving a reply
- Describe the main components of popular AI systems e.g. LLM, web search, agent

::::::::::::::::::::::::::::::::::::::::::::::::

## Why is AI so good at one task and so unreliable at another?

Sally is a Biology PhD student.  While writing up a paper, she pastes a rough paragraph into a chatbot and asks it to make it clearer. In seconds, she has clean, readable prose. Pleased, she asks for a reference to support her main point. The AI replies with plausible authors, a real journal and a sensible year. However, she searches for the paper, and it does not exist.

![Photo by Chidera Faustina Okeke on Unsplash](fig/1-how-generative-ai-works/sally.jpg){alt="A woman in a white coat looking into a microscope" width="30%"}

Why is the same system so good at one task and so unreliable at the other? To answer that, we need to look at what kind of system it is, how it learned, and what happens when you send it a request. We'll work through each of those in the session today.  But first let's start with a brief overview of what AI is.

## Defining AI

Artificial Intelligence, or AI, is a broad term. A useful working definition is:

**AI refers to computer systems that perform tasks which would typically require human intelligence.**

These tasks might include recognising images, understanding language, making recommendations, detecting patterns in data, or playing strategic games.

AI is not a single technique or tool. It is an umbrella term covering a wide range of approaches developed over several decades.

### A Brief History of AI

**Rule-based systems (1950s–1980s)**
Early AI systems relied on explicit rules written by humans. For example, a medical expert system might contain hundreds of “if–then” statements created by specialists, designed to lead to a diagnosis. These systems could perform well in narrow domains but were inflexible and difficult to scale.  For example, a chatbot called ELIZA was developed in 1966, it answered questions only according to explicitly defined rules.

**Statistical approaches (1980s–2000s)**
Researchers began using probability and statistics to handle uncertainty and variability in real-world data. Instead of hard-coded rules, systems estimated likelihoods and made predictions based on data.

**Modern machine learning (2000s–present)**
With increased data and computing power, systems began to "learn" patterns directly from large datasets. Rather than being told exactly what to do, they infer patterns from examples.

![Public domain, via Wikimedia Commons](fig/1-how-generative-ai-works/ELIZA_conversation.png){alt="A conversation with the chatbot ELIZA" width="50%"}


## How do AI, machine learning, deep learning, generative AI and LLMs relate to each other?

AI can be visualised as a set of nested fields. Each inner layer represents a more specific set of techniques within the broader area.


```
┌─────────────────────────────────────────┐
│  Artificial Intelligence                │
│  ┌───────────────────────────────────┐  │
│  │  Machine Learning                 │  │
│  │  ┌─────────────────────────────┐  │  │
│  │  │  Deep Learning              │  │  │
│  │  │  ┌───────────────────────┐  │  │  │
│  │  │  │  LLMs (e.g. GPT, etc) │  │  │  │
│  │  │  └───────────────────────┘  │  │  │
│  │  └─────────────────────────────┘  │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
```
We can interpret this diagram from the outside in:

- **Artificial Intelligence** is the broadest category. It includes any computational method aimed at performing tasks associated with intelligence.
- **Machine Learning** is a subset of AI focused on systems that learn patterns from data rather than relying purely on hand-written rules.
- **Deep Learning** is a subset of machine learning that uses multi-layered neural networks to model complex patterns.
- **Large Language Models (LLMs)** are a specific application of deep learning, trained on vast amounts of text data to generate and understand language.

**Generative AI** is a term used to refer to products such as ChatGPT, Microsoft Copilot and Claude.  These products use LLMs but also have additional functionality which we will look at later on in the session. 

In this session, we will move from the outer layer towards the inner layers, building conceptual understanding at each step.

### Why AI now?

AI research has existed for decades, so why has it become so prominent recently?

Three enabling factors have converged:

1. **Data availability**: The growth of the internet, digital services, sensors, and large-scale data collection has created vast datasets for training models.

2. **Computing power**: Graphics Processing Units (GPUs), originally developed for rendering images in gaming, turned out to be highly effective for the kinds of parallel computations used in deep learning.

3. **Algorithmic advances**: New training methods and model architectures have significantly improved performance, particularly in areas such as image recognition and natural language processing. For example, the transformer architecture underpins most large language models and is the 'T' in ChatGPT. 

The current wave of AI is therefore not the result of a single breakthrough, but the interaction between data, hardware, and improved methods.

## What is a large language model and how is it trained?

Large language models (LLMs) underpin most generative AI tools including ChatGPT, Microsoft Copilot and Claude.

An LLM is a type of deep learning model trained on vast quantities of text, with the goal of learning how language works so that it can generate and respond to text in a coherent, useful way.

The word **"large"** refers to two things at once:

- **The training data:** modern LLMs are trained on trillions of words drawn from books, websites, academic papers, code repositories, and more.
- **The number of parameters:** parameters are the adjustable weights inside the network that are learned during training. Leading models are thought to have hundreds of billions of these values or more, although many providers do not publish the figure.

Despite their apparent sophistication, LLMs are trained on a surprisingly simple objective: **given a sequence of words, predict what word is most likely to come next**.

Consider the sentence:

*The researcher submitted her manuscript to the...*

A well-trained model should assign a high probability to words like *journal* or *publisher*, and a low probability to words like *submarine* or *Tuesday*. By doing this billions of times across an enormous training corpus, the model is forced to learn grammar, facts, writing conventions, and even something resembling reasoning because all of these are encoded in the statistical patterns of language.

In practice, models work with *tokens*, which are pieces of words, not whole words. We use words here for simplicity and return to tokens below.

## How LLMs are trained: pre-training and fine-tuning

### Stage 1: Pre-training

In the pre-training stage, the model is trained from scratch on an enormous, general-purpose body of text. The training objective is to predict the next word. The model adjusts its billions of parameters until it becomes very good at predicting text across a huge range of topics and styles.

Pre-training is extremely resource-intensive. Training a leading LLM can:

- Require thousands of specialised computer chips running in parallel for weeks or months.
- Cost millions of pounds, and for the largest models hundreds of millions, in hardware time and electricity.
- Produce a significant carbon footprint. 

This cost means that pre-trained models are rarely trained from scratch by individual researchers or institutions. Some organisations release **pre-trained base models** that others can build on. Many leading commercial providers do not, and offer only their finished, fine-tuned models.

### Stage 2: Fine-tuning

Once a base model exists, it can be **fine-tuned**. This means it is trained further on a smaller, more targeted dataset to change how it behaves. It helps to separate two kinds of fine-tuning.

**Turning a base model into a chat assistant.** The provider does this before you ever use the tool. The model is trained on examples of good responses, and then on human feedback to make it more helpful, harmless and honest in conversation. Typically, human raters compare different responses to the same prompt and say which is better, and the model is trained to produce more of what they prefer. This is called **Reinforcement Learning from Human Feedback (RLHF)**. It is largely responsible for the conversational, 'helpful assistant' style of tools like ChatGPT.

**Specialising a model for a field or task.** A provider, company or research group can later fine-tune a model further, for example:

- on medical literature to improve its performance on clinical questions.
- on legal documents to better support contract analysis.

## What happens between submitting a prompt and receiving a reply?

You've typed your prompt and pressed Enter.  Here's what happens next:

1. **Your prompt is assembled.** The chat product usually adds its own hidden instructions, such as how to behave and what tone to use, together with the earlier messages in the conversation, before anything reaches the model.
2. **The text is split into tokens.** A token is a piece of text: sometimes a whole short word, sometimes part of a longer one. A tokeniser might split *The dataset was cleaned.* into pieces such as *The*, *data*, *set*, *was*, *clean* and *ed*. Each token is then converted into a list of numbers. Tokens are chosen from statistical patterns in the training text and not from grammatical rules, so they do not always match the way a person would divide a word.
3. **The tokens are processed within the context window.** The context window is the maximum amount of text, measured in tokens, that the model can consider at one time. It has to hold the hidden instructions, the conversation so far, anything you have pasted or uploaded, and the reply itself. Inside the window, the transformer uses a mechanism called **attention** to work out which tokens are relevant to which others. In *She sat on the river bank*, attention connects *bank* with *river*. In *She went to the bank to open an account*, it connects *bank* with *account*. In *The cat ate the mouse because it was hungry*, it helps link *it* to the cat and not the mouse.
4. **The model calculates probabilities for the next token.** For every token it knows, the model gives a probability that it comes next. After *The researcher submitted her manuscript to the*, a token such as *journal* receives a high probability and a token such as *submarine* a very low one.
5. **One token is chosen.** The model does not always pick the single most likely token. It samples from the probabilities, so likelier tokens are chosen more often but not every time. A setting often called **temperature** controls how adventurous the choice is. A low temperature gives more predictable text and a high temperature gives more varied text.
6. **The token is added and the process repeats.** The chosen token is added to the text, and steps 3 to 5 run again to choose the next one. This continues until the model produces a token that means "stop" or reaches a length limit. The tokens are then converted back into text and shown to you. The reply appears gradually on screen because it really is generated one token at a time.

### 'Thinking' or reasoning modes

Many tools offer a 'thinking' or 'reasoning' mode. The model first generates intermediate text, such as a plan, working steps or a check of its draft, and then writes the final reply. It uses the same token-by-token process for both. This often helps with multi-step problems, but takes longer and does not guarantee a correct answer. The intermediate text may be hidden or summarised, and it is not necessarily a faithful account of how the model reached its answer.

### Implications of this process

- **The same prompt can produce different replies.** Because of the random choice in step 5, an answer is not retrieved in the same form each time. If you ask the same question twice, you may get two different answers.
- **The model has a knowledge cutoff.** Its training data stops at a certain date. Unless the product adds a search step (see the next section), the model knows nothing that happened after that date, and it will not necessarily tell you so.
- **The model can hallucinate.** It generates text that is likely to follow the prompt, not text that has been checked against the world. It can write a convincing reference with plausible authors, a real journal name and a sensible year, for a paper that does not exist. A chatbot with no internet access, asked to summarise a web address that does not exist, can still produce a confident summary of the page.
- **This explains the two sides we started with.** To rewrite your paragraph, the model works from text in front of it and draws on the many patterns of clear writing it learned in training. A reference has to be exactly right, and a plain LLM produces it from those same learned patterns, without looking anything up. A believable reference and a real one can be equally likely text. The rewrite still needs checking, because it can subtly change your meaning.
- **The context window is finite.** In a long conversation, or with a very long document, some earlier material may be cut or used less well. A model can appear to forget an instruction you gave at the start.
- **Fluent is not the same as correct.** The model has no way of checking its own statements. A well-written answer is not evidence that the answer is right, so claims, figures and references need checking against a reliable source.


## What components make up popular AI systems such as chatbots and agents?

A product such as ChatGPT, Claude, Gemini or Microsoft Copilot is more than a language model. The LLM is the engine, and the product adds other parts around it that change what it can do and how it can go wrong.

```
 You  -->  [ Product: hidden instructions + conversation history ]
                              |
                           [ LLM ]  <-->  [ Tools: web search, code, files ]
                              |
                            Reply
```

| Component | What it does | What can go wrong |
| --- | --- | --- |
| LLM | Generates text one token at a time from the prompt it receives. | Hallucination, a knowledge cutoff, and answers that vary from run to run. |
| Hidden instructions and conversation history | Set the behaviour and tone of the product and carry the earlier messages forward. | You cannot see the hidden instructions, and they shape the answers. A long history can fill the context window. |
| Web search | Finds current pages and gives their text to the LLM to use in its answer. | Poor or wrong sources, and the LLM misreporting what a source says. |
| Code and file tools | Run code, read uploaded files, do calculations or create images. | The wrong tool is chosen, or its result is misread. |
| Agent | Puts the LLM in a loop so that it chooses its own steps and tools towards a goal. | Takes unwanted actions, such as deleting files or sending messages. Errors build up over many steps. |

### Web search

A plain LLM answers from its training data. When a product adds web search, the process changes. The product (or the model) decides that a search is needed and sends a query to a search engine. The text of the top results is placed in the context window, and the LLM writes an answer based on what it has just been given, often with links to the sources.

This helps with recent events and with questions that need up-to-date facts, because the model is no longer limited by its knowledge cutoff. It also adds new potential problems. The answer can only be as good as the pages that were found. The LLM can still summarise a page inaccurately or combine information from different sources into an incorrect statement. So if you ask for a reference, search makes a real one much more likely, but you still need to open it and check that it says what the reply claims. 

### Tools for code, files and calculations

Many AI products can also run code, read files you upload, make calculations and generate images. For these tasks the LLM does not work alone. For example, it can write a short piece of code, a separate tool runs the code, and the LLM then reports the result. 

### Agents

An **agent** is an LLM in a loop. An agent is given a goal and uses an LLM to interact with whichever tools are needed for the task. Whereas a chatbot will respond to some input and then wait for another prompt, an AI agent will continue generating text and interacting with tools until the goal is met or it hits a token limit. The same product can act as a chatbot for one request and as an agent for another. Agents are covered in detail in webinar 6. For now it is enough to know that an agent is made from the same parts as a chatbot, with more autonomy and less human checking between steps.

The most important difference for you is that an agent can act, not just reply. Depending on the access you give it, it might edit or delete files, run code, submit a form or send an email. A wrong answer can be read and rejected, but a wrong action may already have happened and be hard to undo. Give an agent only the access it needs, keep copies of important files, and ask it to check with you before anything irreversible.

### Examples

Different questions use different combinations of these parts.

- *Explain what a p-value is.* The LLM alone is enough, because the answer comes from patterns in its training data.
- *What were the main findings of the paper published in your field last week?* This needs web search, because the paper is more recent than the training data. Read the paper itself to check the answer.
- *Here is my spreadsheet. Clean the dates, run a regression and tell me what you find.* This needs an LLM, a code execution tool and a tool that can access your spreadsheet. 

::::::::::::::::::::::::::::::::::::: keypoints

- AI is the broad field of systems that perform tasks associated with human intelligence. Machine learning is the subset that learns patterns from data, deep learning is machine learning using multi-layered neural networks, generative AI creates new content, and LLMs are generative AI models trained on large amounts of text.
- An LLM is trained in two main stages: pre-training on vast amounts of text to predict the next token, then fine-tuning on smaller datasets, including reinforcement learning from human feedback to make it more helpful.
- A prompt is split into tokens and processed within the model's context window. The reply is generated one token at a time from probabilities, so the same prompt can produce different replies, and fluent text can still be wrong.
- A popular AI system is more than an LLM. It adds hidden instructions and conversation history, web search for current information, tools for code and files, and agents, which use these in a loop to carry out multi-step tasks.

::::::::::::::::::::::::::::::::::::::::::::::::
