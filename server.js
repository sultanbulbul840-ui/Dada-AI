import "dotenv/config";
import express from "express";
import path from "node:path";
import { fileURLToPath } from "node:url";

const app = express();
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3000);
const API_KEY = process.env.GEMINI_API_KEY;
const CHAT_MODEL = "gemini-3.5-flash-lite";
const IMAGE_MODEL = process.env.GEMINI_IMAGE_MODEL || "gemini-nano-banana-3";
const INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions";

app.disable("x-powered-by");
app.use((req, res, next) => {
  // The API is called by the standalone HTML and a Capacitor WebView.
  // For a production service, replace wildcard CORS with an allow-list.
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  res.setHeader("Access-Control-Allow-Methods", "GET,POST,OPTIONS");
  if (req.method === "OPTIONS") return res.sendStatus(204);
  next();
});
app.use(express.json({ limit: "18mb" }));
app.use(express.static(path.join(__dirname, "public"), { maxAge: 0, etag: false }));

// Lightweight demo rate limit. Add user authentication and production rate limiting before public deployment.
const hits = new Map();
app.use("/api", (req, res, next) => {
  const key = req.ip;
  const now = Date.now();
  const recent = (hits.get(key) || []).filter(time => now - time < 60_000);
  if (recent.length >= 40) return res.status(429).json({ error: "Çok fazla istek gönderildi. Bir dakika sonra tekrar dene." });
  recent.push(now);
  hits.set(key, recent);
  next();
});

const MODES = {
  silly: { maxOutputTokens: 500, instruction: "Salak mod: Zararsız, şakacı ve absürt bir üslup kullan. Ciddi konularda doğru ve güvenli kal." },
  weak: { maxOutputTokens: 600, instruction: "Zayıf mod: Çok kısa, sade ve temel seviyede yanıt ver." },
  normal: { maxOutputTokens: 1200, instruction: "Normal mod: Dengeli, doğal ve anlaşılır yanıtlar ver." },
  medium: { maxOutputTokens: 1800, instruction: "Orta mod: Biraz daha ayrıntılı açıkla, gerektiğinde örnek ver." },
  high: { maxOutputTokens: 2600, instruction: "Yüksek mod: Dikkatli analiz yap, varsayımlarını belirt ve kapsamlı ama anlaşılır yanıt ver." },
  ultra: { maxOutputTokens: 3800, instruction: "Ultra high mod: Karmaşık konuları bölümlere ayır, seçenekleri ve olası sakıncaları değerlendir, belirsizlikleri açıkça belirt." }
};

function requireApiKey() {
  if (!API_KEY) throw new Error("Gemini API anahtarı sunucuda ayarlanmamış. .env dosyasını kontrol et.");
}
async function callInteraction(model, payload) {
  requireApiKey();
  const response = await fetch(INTERACTIONS_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-goog-api-key": API_KEY,
      "Api-Revision": "2026-05-20"
    },
    body: JSON.stringify({ model, store: false, ...payload })
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(`Gemini HTTP ${response.status}: ${JSON.stringify(result)}`);
  return result;
}
function modelOutputBlocks(result) {
  return (result.steps || [])
    .filter(step => step.type === "model_output")
    .flatMap(step => step.content || []);
}
function getText(result) {
  if (typeof result.output_text === "string" && result.output_text.trim()) return result.output_text.trim();
  return modelOutputBlocks(result).filter(block => block.type === "text")
    .map(block => block.text || "").filter(Boolean).join("\n").trim();
}
function getSources(result) {
  const seen = new Set();
  const sources = [];
  for (const block of modelOutputBlocks(result)) {
    for (const annotation of block.annotations || []) {
      if (annotation.type !== "url_citation") continue;
      const url = annotation.url || annotation.uri;
      if (!url || seen.has(url)) continue;
      seen.add(url);
      sources.push({ title: annotation.title || url, url });
    }
  }
  // Some API revisions also include a direct grounding metadata collection.
  for (const source of result.grounding_metadata?.grounding_chunks || []) {
    const url = source.web?.uri;
    if (!url || seen.has(url)) continue;
    seen.add(url);
    sources.push({ title: source.web.title || url, url });
  }
  return sources.slice(0, 8);
}
function getImage(result) {
  if (result.output_image?.data) {
    return { mimeType: result.output_image.mime_type || "image/png", data: result.output_image.data };
  }
  const block = modelOutputBlocks(result).find(item => item.type === "image" && item.data);
  return block ? { mimeType: block.mime_type || "image/png", data: block.data } : null;
}
function cleanImageInput(image) {
  if (typeof image !== "string") throw new Error("Fotoğraf verisi bulunamadı.");
  const match = image.match(/^data:(image\/(?:png|jpeg|webp));base64,([\s\S]+)$/);
  if (!match) throw new Error("Fotoğraf PNG, JPEG veya WEBP olmalı.");
  if (match[2].length > 14_000_000) throw new Error("Fotoğraf çok büyük. Daha küçük bir görsel seç.");
  return { mimeType: match[1], data: match[2] };
}

app.post("/api/chat", async (req, res) => {
  try {
    const { messages = [], mode = "normal", webSearch = false } = req.body || {};
    if (!Array.isArray(messages) || !messages.length) return res.status(400).json({ error: "Mesaj bulunamadı." });
    const profile = MODES[mode] || MODES.normal;
    const transcript = messages.slice(-24).map(item => {
      const role = item.role === "model" ? "DADA" : "Kullanıcı";
      return `${role}: ${String(item.text || "").slice(0, 12000)}`;
    }).filter(Boolean).join("\n\n");
    if (!transcript.trim()) return res.status(400).json({ error: "Geçerli bir mesaj bulunamadı." });
    const payload = {
      input: transcript,
      system_instruction: `Sen DADA AI'sın. Türkçe, sıcak, açık ve yardımcı yanıt ver. Bilmediğin bilgiyi uydurma. Güncel bilgi gerekiyorsa Google Arama aracını kullan. ${profile.instruction}`,
      generation_config: { max_output_tokens: profile.maxOutputTokens }
    };
    if (webSearch) payload.tools = [{ type: "google_search" }];
    const result = await callInteraction(CHAT_MODEL, payload);
    res.json({ answer: getText(result) || "Şu anda yanıt oluşturamadım.", sources: webSearch ? getSources(result) : [], mode, model: CHAT_MODEL });
  } catch (error) { res.status(500).json({ error: error.message || "Sohbet hatası." }); }
});

app.post("/api/analyze", async (req, res) => {
  try {
    const { image, prompt = "Bu fotoğrafta neler görüyorsun? Türkçe ve dikkatli biçimde anlat." } = req.body || {};
    const photo = cleanImageInput(image);
    const result = await callInteraction(CHAT_MODEL, {
      input: [
        { type: "text", text: String(prompt).slice(0, 2000) },
        { type: "image", mime_type: photo.mimeType, data: photo.data }
      ],
      system_instruction: "Sen DADA AI'sın. Fotoğrafta gerçekten görülebilen ayrıntıları anlat; emin olmadığın şeyleri kesinmiş gibi söyleme. Türkçe yanıt ver.",
      generation_config: { max_output_tokens: 1400 }
    });
    res.json({ answer: getText(result) || "Görüntü hakkında yanıt oluşturamadım." });
  } catch (error) { res.status(500).json({ error: error.message || "Görüntü analizi başarısız." }); }
});


async function runCloudflareImage(prompt, photo = null) {
  const token = process.env.CLOUDFLARE_API_TOKEN;
  const account = process.env.CLOUDFLARE_ACCOUNT_ID;

  if (!token || !account) {
    throw new Error("Cloudflare bilgisi eksik: " + (!token ? "CLOUDFLARE_API_TOKEN okunamıyor. " : "") + (!account ? "CLOUDFLARE_ACCOUNT_ID okunamıyor." : ""));
  }

  const form = new FormData();
  form.append("prompt", String(prompt).slice(0, 3000));
  form.append("width", "1024");
  form.append("height", "1024");

  if (photo) {
    const bytes = Buffer.from(photo.data, "base64");
    const blob = new Blob([bytes], { type: photo.mimeType });
    form.append("input_image_0", blob, "reference-image");
  }

  const url = "https://api.cloudflare.com/client/v4/accounts/"
    + encodeURIComponent(account)
    + "/ai/run/@cf/black-forest-labs/flux-2-klein-4b";

  const response = await fetch(url, {
    method: "POST",
    headers: { "Authorization": "Bearer " + token },
    body: form
  });

  const result = await response.json().catch(() => null);

  if (!response.ok || result?.success === false) {
    const detail = result?.errors?.map(e => e.message).join("; ")
      || JSON.stringify(result || {});
    throw new Error("Cloudflare HTTP " + response.status + ": " + detail);
  }

  const image = result?.result?.image || result?.image;
  if (!image) {
    throw new Error("Cloudflare görsel döndürmedi: " + JSON.stringify(result).slice(0, 500));
  }

  return "data:image/png;base64," + image;
}

app.post("/api/edit-image", async (req, res) => {
  try {
    const { image, prompt = "Fotoğrafı doğal ve profesyonel şekilde iyileştir. Kişilerin yüzünü, kimliğini, yaşını ve vücut şeklini mümkün olduğunca koru. Ana konuyu koru." } = req.body || {};
    const photo = cleanImageInput(image);
    const edited = await runCloudflareImage(prompt, photo);
    res.json({ image: edited, explanation: "Fotoğraf düzenleme tamamlandı! 💜" });
  } catch (error) {
    res.status(500).json({ error: error.message || "Fotoğraf düzenlenemedi." });
  }
});

app.post("/api/generate-image", async (req, res) => {
  try {
    const prompt = String((req.body || {}).prompt || "").trim();
    if (!prompt) {
      return res.status(400).json({ error: "Resim açıklaması boş olamaz." });
    }

    const image = await runCloudflareImage(prompt);
    res.json({ image, explanation: "Resmin hazır! 💜" });
  } catch (error) {
    res.status(500).json({ error: error.message || "Resim oluşturulamadı." });
  }
});

app.get("/api/health", (_req, res) => res.json({ ok: true, configured: Boolean(API_KEY), chatModel: CHAT_MODEL, imageModel: IMAGE_MODEL, api: "Gemini Interactions API" }));
app.get("*", (_req, res) => res.sendFile(path.join(__dirname, "public", "index.html")));
app.listen(PORT, () => console.log(`DADA AI 2.4 hazır: http://localhost:${PORT}`));
