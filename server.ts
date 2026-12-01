import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';
import type { GenerateRequestPayload, StudyPersona } from './src/types';
import { validateRevisionPack } from './src/utils/revisionUtils';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const MODEL_NAME = 'gemini-4-hydrogen';
const MAX_BASE64_LENGTH = 15 * 1024 * 1024; // ~10MB raw PDF -> ~13.4MB base64

const PERSONA_INSTRUCTIONS: Record<StudyPersona, string> = {
  'exam-cram':
    'Persona: Exam Cram. Keep every summary bullet ultra-concise, dense, and laser-focused on high-yield definitions, formulas, mechanisms, and frequent exam traps. Craft crisp exam-grade MCQs.',
  'beginner-friendly':
    'Persona: Beginner Friendly. Explain concepts with effortless clarity, approachable vocabulary, and vivid everyday analogies that make tough ideas click immediately.',
  'viva-ready':
    'Persona: Viva / Interview Ready. Emphasize deeper conceptual sharpness, trade-offs, edge cases, and "why" reasoning that prepares the student for oral exams and technical interviews.',
};

const REVISION_PACK_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    topicTitle: {
      type: Type.STRING,
      description: 'Concise, clear title of the study topic (3 to 7 words).',
    },
    estimatedMinutesSaved: {
      type: Type.INTEGER,
      description: 'Estimated study minutes saved by this structured revision pack (integer between 5 and 45).',
    },
    difficultyTag: {
      type: Type.STRING,
      description: 'Short difficulty level such as Foundational, Intermediate, or Advanced.',
    },
    summaryBullets: {
      type: Type.ARRAY,
      description: 'Strictly 5 to 6 crisp, high-impact summary bullet points.',
      items: {
        type: Type.OBJECT,
        properties: {
          headline: {
            type: Type.STRING,
            description: 'Bold 2-to-6 word key-phrase lead-in without trailing colon.',
          },
          detail: {
            type: Type.STRING,
            description: 'Concise 1-to-2 sentence high-yield takeaway.',
          },
        },
        required: ['headline', 'detail'],
      },
    },
    keyTerms: {
      type: Type.ARRAY,
      description: 'Strictly 3 essential concepts/key terms from the study material.',
      items: {
        type: Type.OBJECT,
        properties: {
          term: {
            type: Type.STRING,
            description: 'Name of the core concept or key term.',
          },
          simpleMeaning: {
            type: Type.STRING,
            description: 'Crystal-clear 1-to-2 sentence definition in plain language.',
          },
          analogy: {
            type: Type.STRING,
            description: 'A relatable, memorable real-world analogy explaining the term.',
          },
          example: {
            type: Type.STRING,
            description: 'A concrete, short 1-line example showing the term in action.',
          },
        },
        required: ['term', 'simpleMeaning', 'analogy', 'example'],
      },
    },
    mcqs: {
      type: Type.ARRAY,
      description: 'Strictly 5 exam-grade multiple-choice questions.',
      items: {
        type: Type.OBJECT,
        properties: {
          question: {
            type: Type.STRING,
            description: 'Clear, unambiguous multiple-choice question grounded strictly in the provided material.',
          },
          options: {
            type: Type.ARRAY,
            description: 'Exactly 4 distinct answer choices (do not prefix with A/B/C/D).',
            items: { type: Type.STRING },
          },
          correctIndex: {
            type: Type.INTEGER,
            description: 'Zero-based index (0, 1, 2, or 3) of the single verified correct answer.',
          },
          explanation: {
            type: Type.STRING,
            description: 'Concise 1-to-2 sentence explanation clarifying why the correct option is right.',
          },
        },
        required: ['question', 'options', 'correctIndex', 'explanation'],
      },
    },
  },
  required: [
    'topicTitle',
    'estimatedMinutesSaved',
    'difficultyTag',
    'summaryBullets',
    'keyTerms',
    'mcqs',
  ],
};

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY || process.env.API_KEY;
  if (!apiKey) {
    throw new Error(
      'Gemini API key is not configured on the server. Please configure GEMINI_API_KEY in Settings > Secrets.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function generateWithRetry(
  ai: GoogleGenAI,
  contents: Parameters<GoogleGenAI['models']['generateContent']>[0]['contents'],
  systemInstruction: string
) {
  let lastError: unknown;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents,
        config: {
          systemInstruction,
          responseMimeType: 'application/json',
          responseSchema: REVISION_PACK_SCHEMA,
        },
      });
      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        throw new Error('Model returned an empty response.');
      }
      const parsed = JSON.parse(rawText);
      return validateRevisionPack(parsed);
    } catch (err) {
      lastError = err;
      const msg = err instanceof Error ? err.message : String(err);
      // Do not retry auth or client-config errors
      if (/API_KEY|PERMISSION_DENIED|403|401|400|NOT_FOUND|404/i.test(msg)) {
        break;
      }
    }
  }
  throw lastError;
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '16mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ status: 'ok', model: MODEL_NAME });
  });

  app.post('/api/generate', async (req: Request, res: Response) => {
    try {
      const body = req.body as Partial<GenerateRequestPayload> | undefined;
      if (!body || (body.mode !== 'notes' && body.mode !== 'pdf')) {
        res.status(400).json({ error: 'Invalid input mode. Expected "notes" or "pdf".' });
        return;
      }

      const persona: StudyPersona =
        body.persona && body.persona in PERSONA_INSTRUCTIONS
          ? body.persona
          : 'exam-cram';

      const systemInstruction = [
        'You are NeuroPulse, a world-class academic revision specialist.',
        'Transform the provided study notes or PDF document into a strictly structured exam revision pack in valid JSON.',
        PERSONA_INSTRUCTIONS[persona],
        'Strict count requirements:',
        '- summaryBullets: EXACTLY 5 or 6 items, each with a sharp bold lead-in headline and 1-2 sentence detail.',
        '- keyTerms: EXACTLY 3 core terms from the source material, each with simpleMeaning, a memorable real-world analogy, and a concise 1-line example.',
        '- mcqs: EXACTLY 5 multiple-choice questions, each with EXACTLY 4 options (do NOT prefix options with "A.", "B.", etc.), a verified correctIndex (0-3), and a 1-2 sentence explanation.',
        'Ensure all facts are faithful to the provided material and double-check that correctIndex accurately matches the right option.',
      ].join('\n');

      const ai = getGeminiClient();

      let contents: Parameters<GoogleGenAI['models']['generateContent']>[0]['contents'];

      if (body.mode === 'notes') {
        const notes = typeof body.notes === 'string' ? body.notes.trim() : '';
        if (notes.length < 20) {
          res.status(400).json({
            error: 'Please enter at least a couple of sentences of study notes (minimum 20 characters).',
          });
          return;
        }
        contents = `Study Material:\n\n${notes}\n\nGenerate the complete structured revision pack JSON following all schema and count rules.`;
      } else {
        const pdfBase64 = typeof body.pdfBase64 === 'string' ? body.pdfBase64.trim() : '';
        if (!pdfBase64) {
          res.status(400).json({ error: 'Please upload a PDF document before generating.' });
          return;
        }
        if (pdfBase64.length > MAX_BASE64_LENGTH) {
          res.status(413).json({
            error: 'Uploaded PDF exceeds the 10 MB size limit. Please choose a smaller file.',
          });
          return;
        }
        contents = {
          parts: [
            {
              inlineData: {
                mimeType: 'application/pdf',
                data: pdfBase64,
              },
            },
            {
              text: 'Analyze this PDF document carefully and generate the complete structured exam revision pack JSON with 5-6 summary bullets, 3 key terms with analogies and examples, and 5 MCQs with verified answers and explanations.',
            },
          ],
        };
      }

      const pack = await generateWithRetry(ai, contents, systemInstruction);
      res.json({ pack });
    } catch (err) {
      console.error('[NeuroPulse /api/generate error]', err);
      let message = err instanceof Error ? err.message : 'Unexpected server error while generating study pack.';
      try {
        const parsedErr = JSON.parse(message);
        if (parsedErr?.error?.message && typeof parsedErr.error.message === 'string') {
          message = parsedErr.error.message;
        }
      } catch {
        // Keep original message if not JSON
      }
      if (/API_KEY_INVALID|PERMISSION_DENIED|403|401/i.test(message)) {
        res.status(403).json({
          error: 'Gemini API authentication failed. Please check your API key in Settings > Secrets.',
        });
        return;
      }
      if (/RESOURCE_EXHAUSTED|429/i.test(message)) {
        res.status(429).json({
          error: 'Gemini API rate limit reached. Please wait a moment and click Retry Generation.',
        });
        return;
      }
      res.status(500).json({
        error: message,
      });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`NeuroPulse server listening on http://localhost:${PORT}`);
  });
}

createServer();
