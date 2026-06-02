import express from "express";
import path from "path";
import fs from "fs";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

// Initialize the Gemini client utility on the server with User-Agent header for telemetry
const apiKey = process.env.GEMINI_API_KEY;
let ai: GoogleGenAI | null = null;

if (apiKey) {
  ai = new GoogleGenAI({
    apiKey: apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      }
    }
  });
}

const app = express();
const PORT = 3000;

app.use(express.json());

// Absolute path to simulator file storage files on server-side
const scoresFilePath = path.join(process.cwd(), "scores.txt");

// Setup default scores file if not exists
if (!fs.existsSync(scoresFilePath)) {
  fs.writeFileSync(scoresFilePath, "", "utf-8");
}

// In-memory fallback scores state to ensure robust UI updates even if file writes have context restrictions
let inMemoryScores: Array<{
  timestamp: string;
  username: string;
  topic: string;
  difficulty: string;
  score: string;
}> = [];

// Parse scores.txt to load existing entries
function getScoresList() {
  const list: typeof inMemoryScores = [...inMemoryScores];
  try {
    if (fs.existsSync(scoresFilePath)) {
      const content = fs.readFileSync(scoresFilePath, "utf-8");
      const lines = content.split("\n");
      lines.forEach((line) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        // Format: [timestamp] User: name | Topic: topic | Difficulty: diff | Score: score/total
        const match = trimmed.match(/^\[(.*?)\] User: (.*?) \| Topic: (.*?) \| Difficulty: (.*?) \| Score: (.*?)$/);
        if (match) {
          list.push({
            timestamp: match[1],
            username: match[2],
            topic: match[3],
            difficulty: match[4],
            score: match[5],
          });
        }
      });
    }
  } catch (err) {
    console.error("Error reading scores file", err);
  }
  // Remove duplicates and return sorted descending by date/time
  const unique = Array.from(new Map(list.map((item) => [`${item.timestamp}-${item.username}`, item])).values());
  return unique.reverse(); // Newest first
}

// API Routes FIRST

// 1. Get all scores
app.get("/api/scores", (req, res) => {
  res.json(getScoresList());
});

// 2. Clear all scores
app.post("/api/scores/clear", (req, res) => {
  try {
    fs.writeFileSync(scoresFilePath, "", "utf-8");
    inMemoryScores = [];
    res.json({ success: true, message: "Scores cleared successfully." });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to clear scores file." });
  }
});

// 3. Post a score (persists to scores.txt and appends to memory)
app.post("/api/scores", (req, res) => {
  const { username, score, total, topic, difficulty } = req.body;
  if (!username) {
    return res.status(400).json({ error: "Username is required" });
  }

  const timestamp = new Date().toISOString().replace("T", " ").substring(0, 19);
  const logLine = `[${timestamp}] User: ${username} | Topic: ${topic} | Difficulty: ${difficulty} | Score: ${score}/${total}\n`;

  try {
    fs.appendFileSync(scoresFilePath, logLine, "utf-8");
  } catch (err) {
    console.error("Failed to append to scores.txt", err);
  }

  // Push to in-memory score logs as well
  inMemoryScores.push({
    timestamp,
    username,
    topic,
    difficulty,
    score: `${score}/${total}`,
  });

  res.json({ success: true, timestamp });
});

// 4. AI-Powered Quiz Generation Route using Gemini-3.5-flash
app.post("/api/gemini/quiz", async (req, res) => {
  const { topic, difficulty, format } = req.body;

  if (!topic || !difficulty) {
    return res.status(400).json({ error: "Topic and difficulty are required." });
  }

  if (!ai) {
    return res.status(503).json({
      error: "Gemini API key is not configured in Secrets.",
      explanation: "Please add GEMINI_API_KEY in the Settings > Secrets menu."
    });
  }

  // Choose appropriate wording based on MCQ vs short answer (fill-in-the-blank)
  const isMcq = format === "Multiple Choice";
  const selectInstructions = isMcq
    ? "Each question object MUST contain an 'options' array with exactly 4 distinct and plausible options, plus a 'answer' property matching exactly one of those options."
    : "Each question object MUST NOT contain an 'options' array. The 'answer' should be a single brief word or short phrase (e.g. 'interpreting language' or 'Guido van Rossum').";

  const systemInstruction = `You are a professional educational Quiz Generator. Your goal is to generate exactly 5 distinct, high-quality quiz questions about "${topic}" on a difficulty level of "${difficulty}".
${selectInstructions}
Ensure that the answers are accurate, and provide an educational, clear explanation explaining why the correct answer is right.
Do not include any greeting or conversational filler; return exactly the parsed array matching the requested response schema.`;

  try {
    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: `Generate 5 structured questions focusing on "${topic}" with a difficulty of "${difficulty}".`,
      config: {
        systemInstruction,
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              question: {
                type: Type.STRING,
                description: "The full text of the question."
              },
              options: isMcq ? {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: "Exactly 4 options."
              } : undefined,
              answer: {
                type: Type.STRING,
                description: "The correct answer word or phrase. If Multiple Choice, must match exactly one of the options."
              },
              explanation: {
                type: Type.STRING,
                description: "A short professional context explaining why the answer is correct."
              },
              topic: {
                type: Type.STRING,
                description: "The main subfield category of this question."
              },
              difficulty: {
                type: Type.STRING,
                description: "The exact difficulty level selected: Easy, Medium, or Hard."
              }
            },
            required: isMcq
              ? ["question", "options", "answer", "explanation", "topic", "difficulty"]
              : ["question", "answer", "explanation", "topic", "difficulty"]
          }
        }
      }
    });

    const parsedData = JSON.parse(response.text || "[]");
    res.json({ questions: parsedData });
  } catch (err: any) {
    console.error("Gemini compilation error:", err);
    res.status(500).json({
      error: err.message || "Failed to generate AI quiz content.",
      details: err
    });
  }
});

// Vite middleware for dev or Static delivery for production
async function runServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`AI Quiz Generator server listening at http://0.0.0.0:${PORT}`);
  });
}

runServer();
