/**
 * Real JWT authentication client backed by FastAPI (/api/auth/register, /login, /me).
 * Stores the bearer token + user snapshot in localStorage so sessions persist across reloads.
 */

export interface AskitUser {
  id: number | string;
  name: string;
  email: string;
  createdAt: string;
}

const SESSION_KEY = "askit_session_v1";
const TOKEN_KEY = "askit_token_v1";

function getBaseUrl(): string {
  if (process.env.NEXT_PUBLIC_API_URL) {
    return process.env.NEXT_PUBLIC_API_URL.replace(/\/$/, "");
  }
  if (typeof window !== "undefined") {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  return "http://localhost:8000";
}

interface AuthApiResponse {
  access_token: string;
  token_type: string;
  user: {
    id: number;
    name: string;
    email: string;
    created_at: string;
  };
}

function saveSession(data: AuthApiResponse): AskitUser {
  const user: AskitUser = {
    id: data.user.id,
    name: data.user.name,
    email: data.user.email,
    createdAt: data.user.created_at,
  };
  window.localStorage.setItem(TOKEN_KEY, data.access_token);
  window.localStorage.setItem(SESSION_KEY, JSON.stringify(user));
  return user;
}

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem(TOKEN_KEY);
}

export function getSession(): AskitUser | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(SESSION_KEY);
    return raw ? (JSON.parse(raw) as AskitUser) : null;
  } catch {
    return null;
  }
}

export function clearSession() {
  if (typeof window !== "undefined") {
    window.localStorage.removeItem(TOKEN_KEY);
    window.localStorage.removeItem(SESSION_KEY);
  }
}

async function parseError(res: Response, fallback: string): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
  } catch {
    // ignore non-JSON
  }
  return fallback;
}

export async function registerUser(
  name: string,
  email: string,
  password: string
): Promise<AskitUser> {
  const res = await fetch(`${getBaseUrl()}/api/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: name.trim(), email: email.trim(), password }),
  });
  if (!res.ok) {
    throw new Error(await parseError(res, "Could not create account."));
  }
  return saveSession((await res.json()) as AuthApiResponse);
}

export async function loginUser(email: string, password: string): Promise<AskitUser> {
  const res = await fetch(`${getBaseUrl()}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email: email.trim(), password }),
  });
  if (!res.ok) {
    throw new Error(await parseError(res, "Invalid email or password."));
  }
  return saveSession((await res.json()) as AuthApiResponse);
}

export function startGuestSession(): AskitUser {
  const guest: AskitUser = {
    id: "guest",
    name: "Guest Analyst",
    email: "guest@askit.local",
    createdAt: new Date().toISOString(),
  };
  window.localStorage.setItem(SESSION_KEY, JSON.stringify(guest));
  return guest;
}
