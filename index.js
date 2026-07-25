import { initChatModel } from "langchain";
import "dotenv/config";
import { Annotation, END, START, StateGraph } from "@langchain/langgraph";
import express from "express";

const app = express();
app.use(express.json());

const llm = await initChatModel("gemini-3.5-flash-lite", {
  modelProvider: "google-genai",
});

const State = Annotation.Root({
  prompt: Annotation,
  aiResponse: Annotation,
});

const callLLM = async (state) => {
  const llm = await initChatModel("gemini-3.5-flash-lite", {
    modelProvider: "google-genai",
  });
  const res = await llm.invoke([
    {
      role: "system",
      content:
        "You are an Helpful Coding Assistant that give response of user input. Don't generate more than 20 words",
    },
    { role: "human", content: state.prompt },
  ]);
  return { aiResponse: res.content };
};

const graph = new StateGraph(State)
  .addNode("agent_call", callLLM)
  .addEdge(START, "agent_call")
  .addEdge("agent_call", END)
  .compile();

app.post("/chat", async (req, res) => {
  const { input } = req.body;
  const result = await graph.invoke({ prompt: input });

  return res.status(200).json({ user: result.prompt, ai: result.aiResponse });
});

app.listen(3000, () => {
  console.log("listening to port: 3000");
});
