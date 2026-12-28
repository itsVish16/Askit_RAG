import { NextRequest } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const HOP_BY_HOP_REQUEST_HEADERS = new Set([
  "host",
  "connection",
  "content-length",
  "transfer-encoding",
  "accept-encoding",
]);

const FORWARDED_RESPONSE_HEADERS = [
  "content-type",
  "cache-control",
  "x-request-id",
  "x-accel-buffering",
];

function getBackendUrl(): string {
  const raw = process.env.BACKEND_URL || process.env.API_URL || "http://localhost:8000";
  return raw.replace(/\/$/, "");
}

async function proxy(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<Response> {
  const { path } = await context.params;
  if (!path.length || path[0] !== "api") {
    return Response.json({ detail: "Forbidden proxy path." }, { status: 403 });
  }
  const upstreamUrl = new URL(`${getBackendUrl()}/${path.join("/")}`);
  upstreamUrl.search = req.nextUrl.search;

  const headers = new Headers();
  req.headers.forEach((value, key) => {
    if (!HOP_BY_HOP_REQUEST_HEADERS.has(key.toLowerCase())) {
      headers.set(key, value);
    }
  });

  const hasBody = req.method !== "GET" && req.method !== "HEAD";
  let upstream: Response;
  try {
    upstream = await fetch(upstreamUrl, {
      method: req.method,
      headers,
      body: hasBody ? req.body : undefined,
      cache: "no-store",
      // Required by Node fetch when forwarding a ReadableStream request body.
      ...(hasBody ? ({ duplex: "half" } as Record<string, unknown>) : {}),
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Backend unreachable.";
    return Response.json(
      { detail: `Upstream proxy error: ${message}` },
      { status: 502 }
    );
  }

  const resHeaders = new Headers();
  for (const name of FORWARDED_RESPONSE_HEADERS) {
    const val = upstream.headers.get(name);
    if (val) resHeaders.set(name, val);
  }

  return new Response(upstream.body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: resHeaders,
  });
}

export async function GET(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, context);
}

export async function POST(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, context);
}

export async function PUT(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, context);
}

export async function DELETE(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, context);
}
