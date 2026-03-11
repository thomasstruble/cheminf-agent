# Cheminformaics LangGraph Agent

This is a LangGraph agent that can be used to perform cheminformatics tasks. I started this to learn a few things. I was mostly interested in seeing how easy it is to throw some common cheminformatics tasks into an agentic system with guardrails. Most of these can already be done with things like skills in claude code but for a general day to day user like a chemist is that necessary to set those things up? 

Questions I had/answered:

1. Can I build data and chemistry agents fairly easily. The answer is yes althought it does take time. I drafted the first architecture of the system without an agent coding partner then leanded on antigravity and opencode + github copilot backend to build it out further and slap on the POC UI.

The thing I struggled with the most is looping and making sure the agent doesn't get stuck.  I wanted a supervisor agent that would call sub agents so this is how I architected it

```mermaid
graph TD
    User[User Input] <--> Supervisor[Supervisor Agent]
    Supervisor <--> DataAgent[Data Agent]
    Supervisor <--> ChemistryAgent[Chemistry Agent]
    Supervisor <--> DesignAgent[Design Agent]
    DataAgent --> DataTools[Data Tools]
    ChemistryAgent --> ChemistryTools[Chemistry Tools]
    DesignAgent --> DesignTool[Enumeration/Design Tools]
```

2. Can I use local llm's like qwen3.5 to run this. I was thinking since a system that uses langgraph is much more constrained than something like claude code, it might be fine to run on an llm that doesn't require as much resources. This would be nice because then we could deploy for much cheaper. The answer is yes it will work but gemini 2.5 flash was a good balance. It is pretty cheap already using the vertex ai api and doesn't get confused as much. My local llm system can only really run up to 30-40b parameter models so I suspect maybe just a slightly larger 80b or the gpt-oss 120b might be a better fit but in that case the small haiku or flash model might be as cost effective.

# Dependencies

* Langsmith api key if you want to debug using their platform (probably easiest but doesen't have ability to upload csv files)
* Vertex API service account json auth where your service account has access to the vertex AI api service
* I haven't tried but I suspect you could swap in openrouter api as an openai type api, this is probably the easiest but also openrouter is not the cheapest option

# Running

### 1. Build docker image 
```bash
docker build -t cix-agent .
```

### 2. Make an .env file from example
It's really only set up to use vertex ai or any openai compatable api. 

### 3. run the container

This is mostly development for me so I didn't copy the files into the docker image so mount your directory. Another option I use is to mount a servce account key for vertex ai and use the google cloud cli to login inside the container.

```bash
docker run -it -p 8123:8123 --rm --env-file .env -v $$(pwd):/app cix-agent
```

### 4. If using vertex ai or you added bedrock or something you'll need to login in the container or have some service account key or the api key in the env file which is injected during docker container start

```bash
#example, I mounted my service account key to /srvacct/my-key.json with another -v option in the docker run
gcloud auth activate-service-account --key-file="/srvacct/my-key.json"
```

### 5. Deploy/run
There are three options:
```bash
#use ui
uv run streamlit run ui.py

# run on langsmith using your own backend run locally
uv run langgraph dev --host 0.0.0.0 --port 8123 --no-browser

# run on command line
uv run python main.py
```

## Key Capabilities

- Multi-agent orchestration with a supervisor that routes requests across data, chemistry analysis, design, decomposition, and visualization agents.
- Session-scoped workflows with file uploads and generated report artifacts stored under `./sessions/<thread_id>/`.
- Data loading and dataframe operations over shared in-memory datasets, including support for derived datasets created by analysis steps.
- Cheminformatics tooling with RDKit for SMILES validation, descriptor calculation, substructure search, scaffold SAR summaries, and activity cliff analysis.
- Molecule design and decomposition utilities for reaction enumeration, Free-Wilson style mixing, and R-group decomposition.
- Visualization/report generation with Plotly JSON outputs (dataset overviews, scatter plots, distributions, and molecule card views) rendered in Streamlit.
- Multiple runtime modes: Streamlit UI, LangGraph backend server, and command-line chat interface.
