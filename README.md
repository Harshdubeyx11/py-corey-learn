# AI-FLOW

## Why Python is used for AI
- python is the base for all the AI applications because of is simplicity of syntax 

- multiple python libraries are written in libraries like c++ so they are faster so they have the efficiency of c++ in python language

- pip is the utility which lets you install all the modules available in python 


## Learnings

- Immutable objects are those whose values cant be changed like tuples whereas mutable objects are those who's values can be changed like lists 

- functions modularize our code

- Entity = class , properties = attributes , function - methods , Instances = objects

- Constructor is a special kind of a method/function only which runs automatically to initialize a new object

- functions/methods define a action or behaviour

- Instances/objects are the variables or individual objects created from class eg emp1 , emp2 , emp3

- Entity/Class eg class Employee

- An agent is an application that runs a model in a loop with tools so it can take actions toward a goal

- The context window is not a place where things are stored. It is a limit: the maximum amount of text (tokens) the model can read in one request.

- So the context of your chat is stored in databases or servers , thats why when you close the app and reopen you can still get your context as the backend collects the history 


## AI FLOW
1. You type a message
2. Backend saves it in the chat database (ordinary servers)
3. Backend builds ONE big prompt:
     system instructions
   + conversation history (the list)
   + your new message
   + tool descriptions
   + (optional) retrieved memory/document text
4. Prompt goes to an inference server (GPU machine)
5. Tokenizer: text → token numbers
6. Model: embeddings → transformer layers with attention
         → probabilities for the next token
7. One token is picked, appended, and the process repeats
   until the reply is complete (streamed to you as it goes)
8. Reply is saved to the chat database


## Extra Info about LLM's

1. When the context window gets big and context window limit get exceeded , the LLM either drops the older messages or summarizes the past history to make more limit 

2. For each query token/word the user sends , the model reiterates over all the other tokens it has to predict the next best token to put in the answer

3. KV-cache: 
+ Recomputing attention over the whole conversation for every new token would be very slow. So while generating, the model saves intermediate results for the earlier tokens (called the key-value cache) in GPU memory and reuses them. This is temporary and exists only for that request. It's an optimization, not long-term memory.

+ stores the model's intermediate attention calculations for tokens already processed, so it doesn't recompute them for every new token. It lasts for one request.

4. 2 types of memory: 
    + Long-term memory: This is where the LLM stores important information in a database , later it retrives relevant notes and info from the database and pastes it into the new session as context or RAG takes place.

    + Short-term memory: Context window saved in list

5. FLOW: 
+ Initially the model is already built on weights, feedbacks , backpropogation , fine/hyper tuning machine learning. Then, 
+ So user start a new session
+ LLM it loads up past important info in new session via RAG
+ the user types query
+ the backend builds a full input with : system instructions/rules , new query , context window list data 
+ tokenizer converts the query texts into tokens 
+ LLM creates embeddings stores in the vector db
+ does answer generation by re-iterating whole knowledge base it has for each user query token to generate top K next best answer token and puts in the answer
+ reply is given to us and added in the history context window list 

6. All the model knows is what is either copied from the database(the key info history) , the sessions context in list , trained weights of model and rules applied on it 

7. The rules applied on specific models are called the System-prompts -> hidden instructions from the app that go at the top of every request (tone, rules, tools available).

8. How models do get updated: Models improve only through new training runs, which are deliberate, planned engineering projects:

+ Collect and clean new data.
+ Pre-train a new model (or continue training), which takes enormous compute.
+ Fine-tune it with human feedback and other methods so it behaves well.
+ Test it for safety and quality.
+ Release it as a new version (that's why you see numbered releases like Sonnet 4, 4.5, and so on).

9. Sources of search for Knowledge by chatbot/LLM: 
+ Models's weight(trained knowledge) : During training, patterns from huge amounts of text were compressed into billions of numbers.

+ Current Context window : When the context contradicts my trained knowledge, the context usually wins, since it is more specific to your situation.

+ Tools (web search, file reading, connectors):
web search tool is available. A tool call works like this --> I decide a search is needed and output a structured request.The app runs the search and returns results as text.That text enters my context, and I write the answer from it, usually citing sources.

+ RAG from past relevant history which gets loaded up in current context window of session 

20. How I decide which source to use:
+ Is the answer in your message or uploaded files? →use context
+ Does it depend on current info (CEO, prices, news,latest versions, laws, "right now")? → use web search
+ Is it stable, well-known knowledge? → answer from weights
+ Is it about your saved notes/past chats?→ memory/ retrieval, if enabled

21. Model training process: 

+ LLM's are trained of hundreds and thousands of GPU's working together.

+ Stage 0  Prepare: choose architecture, collect and clean data, build tokenizer

+ Stage 1  Pre-training: predict the next token over trillions of tokens(loss → backpropagation → gradient descent, repeated endlessly) → knowledgeable BASE model that just continues text

+ Stage 2  Supervised fine-tuning: learn from curated prompt/ideal-response pairs → follows instructions like an assistant

+ Stage 3  Preference training: RLHF, Constitutional AI / RLAIF, reinforcement learning on checkable tasks → more helpful, honest, safe

+ Stage 4  Evaluation, red-teaming, safety testing, release→ weights frozen and deployed 

22. Temperature: 
+ Recall that at each step the model outputs a probability for every possible next token. The model must then pick one token from this distribution. Temperature controls how it picks.

+ Temperature does not mean temperature literally.

+ Temperature is a parameter sent along with the request to the model.

+ Before the probabilities are finalized, the model's raw scores (called logits) are divided by the temperature value, then passed through a function called softmax that converts them into probabilities:
    + probability = softmax(logits / temperature)

+ ![alt text](images/image.png)
+ ![alt text](images/image-1.png)

22. Chosing next token methods: 
+ temperature
+ Top-k: only consider the k most likely tokens, ignore the rest.
+ Top-p (nucleus sampling): only consider the smallest set of tokens whose probabilities add up to p (for example 90%).
+ Max tokens: the maximum length of the reply.
+ Stop sequences: text that ends generation when produced.


## GPU's (Graphic Processing Units)

1. It does the same operations on massive amounts of data at the same time parallely 

2. ![alt text](images/image-2.png)

3. A model with, say, 100 billion weights does on the order of hundreds of billions of multiply-adds for every single token it generates. A CPU would do these mostly one after another, very slowly. A GPU does thousands at the same time.

4. GPU server : A GPU server is a collection of GPU's often 8 per machine.

5. ![alt text](images/image-copy.png)


## Traing process

1. parameters are also called weights which are numbers the model learns automatically from data.

2. Hyperparameters: settings chosen by humans or a search algorithm before the run. The model never learns them.

+ Hyperparameters are required every where before each and every step (pretraining,finetuning,preference training). 

+ Common ones: learning rate, batch size, number of epochs or steps, warmup and learning-rate schedule, weight decay, dropout, optimizer settings, and architecture choices (layers, hidden size, attention heads, context length). For LoRA fine-tuning, add the LoRA rank.

+ Hyperparameter tuning means searching for the best settings, by testing on a validation set (data not used for training). Methods: manual, grid search, random search, Bayesian optimization. For very large models, teams tune on small proxy models and extrapolate with scaling laws, because full runs are too expensive to repeat.

3. Fine-tuning : means taking an already pre-trained model and continuing to train it on a smaller, targeted dataset so its weights are adjusted to gain a specific skill, behavior, style, or domain knowledge.

4. ![alt text](images/image-finetuning.png)


## UV and VENV

1. UV is much faster than any venv because it is made in RUST language 

2. So for different projects you used to have different venv and you had to install a particualr version you have to use in that venv for a particular project and all the required modules/libraries were put in a requirements.txt file which others had to run to install everything in pip 
+ this had a lot a problems 

3. what uv does:
+ ![alt text](images/image-1x.png)

+ ![alt text](images/image-2x.png)

+ ![alt text](images/image-3x.png)

+ ![alt text](images/image-4x.png)


## AI automation vs agentic workflow vs AI agent

1. ![alt text](images/image-3xx.png)

2. ![alt text](images/image-4xx.png)

3. ![alt text](images/image-5xx.png)

4. 