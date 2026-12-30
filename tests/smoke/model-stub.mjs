import { createServer } from "node:http";

const model = "tutor-smoke";

createServer(async (request, response) => {
  if (request.method === "GET" && request.url === "/health") {
    response.writeHead(200).end("ok");
    return;
  }
  if (request.method !== "POST" || request.url !== "/v1/chat/completions") {
    response.writeHead(404).end();
    return;
  }

  let completion;
  try {
    const parts = [];
    for await (const part of request) parts.push(part);
    completion = JSON.parse(Buffer.concat(parts));
  } catch {
    response.writeHead(400).end();
    return;
  }
  if (completion?.model !== model || completion.stream !== true) {
    response.writeHead(400).end();
    return;
  }

  const lastMessage = Array.isArray(completion.messages) ? completion.messages.at(-1) : undefined;
  const suggesting = completion.messages?.[0]?.content?.startsWith("You suggest what a learner");
  const imageQuestion = Array.isArray(lastMessage?.content) &&
    lastMessage.content.some((part) => part.type === "image_url" && part.image_url?.url?.startsWith("data:image/png;base64,")) &&
    lastMessage.content.some((part) => part.type === "text" && part.text.includes("Explain this diagram"));
  if (lastMessage?.role !== "user" || (!suggesting && !imageQuestion && lastMessage.content !== "How can I visualize one half?")) {
    response.writeHead(400, { "Content-Type": "application/json" }).end(JSON.stringify({
      error: { message: "Tutor did not forward the expected smoke-test question." },
    }));
    return;
  }

  response.writeHead(200, { "Content-Type": "text/event-stream" });
  const content = suggesting ? JSON.stringify(["Can I try another fraction?"]) : "Try drawing a fraction bar.";
  const chunks = [
    { delta: { role: "assistant", content }, finish_reason: null },
    { delta: {}, finish_reason: "stop" },
  ];
  for (const chunk of chunks) {
    const event = {
      id: "chatcmpl-tutor-smoke",
      object: "chat.completion.chunk",
      created: 0,
      model,
      choices: [{ index: 0, ...chunk }],
    };
    response.write("data: " + JSON.stringify(event) + "\n\n");
  }
  response.end("data: [DONE]\n\n");
}).listen(8101, "127.0.0.1");
