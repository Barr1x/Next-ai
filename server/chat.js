import path from "path";
import { PDFLoader } from "langchain/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { OpenAIEmbeddings } from "langchain/embeddings/openai";
import { ChatOpenAI } from "@langchain/openai";
import { PromptTemplate } from "langchain/prompts";
import { RetrievalQAChain } from "langchain/chains";
import { TavilySearch } from "@langchain/tavily";
import { createReactAgent } from "@langchain/langgraph/prebuilt";

const chat = async (filePath, query, options = { debug: true }) => {
  let retriever = null;
  let pdfContent = "";

  if (filePath) {
    const loader = new PDFLoader(filePath);
    const data = await loader.load();

    const textSplitter = new RecursiveCharacterTextSplitter({
      chunkSize: 500,
      chunkOverlap: 100,
    });

    const splitDocs = await textSplitter.splitDocuments(data);

    // Add source metadata
    const fileName = path.basename(filePath);
    splitDocs.forEach((doc) => {
      doc.metadata = {
        ...(doc.metadata || {}),
        source: fileName,
        uploadedAt: new Date().toISOString(),
      };
    });

    const embeddings = new OpenAIEmbeddings({
      openAIApiKey: process.env.OPENAI_API_KEY,
    });

    const vectorStore = await MemoryVectorStore.fromDocuments(
      splitDocs,
      embeddings
    );

    const retrieverOptions = {
      k: options.k || 50,
      searchType: "similarity",
    };

    if (options.source) {
      retrieverOptions.filter = { source: options.source };
    }

    retriever = vectorStore.asRetriever(retrieverOptions);
  }

  const model = new ChatOpenAI({
    modelName: "gpt-3.5-turbo",
    openAIApiKey: process.env.OPENAI_API_KEY,
    temperature: 0,
  });

  const search = new TavilySearch({
    apiKey: process.env.TAVILY_API_KEY,
    maxResults: 2,
  });
  const tools = [search];

  // Create ReAct agent
  const agent = await createReactAgent({
    llm: model,
    tools: tools,
  });

  if (retriever) {
    const pdfContext = await retriever.getRelevantDocuments(query);
    pdfContent = pdfContext.map((doc) => doc.pageContent).join("\n\n");
  }

  const enhancedQuery = `Use the following pieces of context or web search to answer the question at the end. Use three sentences maximum and keep the answer as concise as possible.

    Context: ${pdfContent}

    Question: ${query}

    Helpful Answer:`;

  const response = await agent.invoke({
    messages: [{ role: "user", content: enhancedQuery }],
  });

  // Debug: Print source files used
  // if (options.debug) {
  //   if (retriever) {
  //     console.log("Retrieved from sources:");
  //     const pdfContext = await retriever.getRelevantDocuments(query);
  //     const uniqueSources = new Set();
  //     pdfContext.forEach((doc, i) => {
  //       const source = doc.metadata?.source || "Unknown";
  //       uniqueSources.add(source);
  //       console.log(`Chunk ${i + 1}:`, source);
  //     });
  //     console.log("Unique PDF sources used:", Array.from(uniqueSources));
  //   } else {
  //     console.log("No PDF file uploaded - using web search only");
  //   }
  //   console.log("ReAct agent with web search capabilities used");
  // }

  // Format response to match expected format
  return {
    text: response.messages[response.messages.length - 1].content,
  };
};

export default chat;
