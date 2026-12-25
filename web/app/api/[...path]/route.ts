import type { NextRequest } from "next/server";

// L'adresse de l'agent est lue au moment de la requête : la même image Docker fonctionne partout.
const target = () => (process.env.AI_BACKEND_URL ?? "http://127.0.0.1:8100").replace(/\/$/, "");

async function forward(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  if (request.method !== "GET") {
    // Un autre site ouvert dans le navigateur ne doit pas pouvoir modifier les réglages.
    const origin = request.headers.get("origin");
    if (!origin || new URL(origin).host !== request.headers.get("host")) {
      return Response.json({ detail: "Origine refusée" }, { status: 403 });
    }
  }
  const url = `${target()}/api/${path.map(encodeURIComponent).join("/")}${request.nextUrl.search}`;
  try {
    const answer = await fetch(url, {
      method: request.method, cache: "no-store", signal: AbortSignal.timeout(120_000),
      headers: { "content-type": "application/json" }, body: request.method === "GET" ? undefined : await request.text(),
    });
    return new Response(answer.body, { status: answer.status, headers: { "content-type": answer.headers.get("content-type") ?? "application/json" } });
  } catch {
    return Response.json({ detail: "L'agent ne répond pas. Vérifiez que le service « agent » est démarré." }, { status: 502 });
  }
}
export { forward as GET, forward as POST, forward as PUT };
