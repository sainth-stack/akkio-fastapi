import { appStorageScope } from '../renderer/appStorage';
import type { AppDefinition } from '../renderer/useAppDefinition';

export type AppRole = {
  id: string;
  label: string;
  pages: string[];
  canCreate: boolean;
  canApprove: boolean;
  ownRecordsOnly: boolean;
  defaultRegisterRole?: boolean;
};

export type AppUser = {
  username: string;
  password: string;
  name: string;
  role: string;
};

export type AuthModel = {
  enabled: boolean;
  allowRegister: boolean;
  ownerField: string;
  roles: AppRole[];
  users: AppUser[];
  demoHint?: string;
  seed?: string;
};

export type AppSession = {
  username: string;
  name: string;
  role: string;
};

type StoredUsers = { seed: string; users: AppUser[] };

export function authModelOf(definition: AppDefinition | null | undefined): AuthModel | null {
  const model = (definition?.meta as { authModel?: AuthModel } | undefined)?.authModel;
  if (!model?.enabled || !Array.isArray(model.roles) || !model.roles.length) return null;
  return model;
}

function sessionKey(): string {
  return `akkio-app-session:${appStorageScope()}`;
}

function usersKey(seed: string): string {
  return `akkio-app-users:${appStorageScope()}:${seed || 'default'}`;
}

export function loadSession(): AppSession | null {
  try {
    const raw = window.localStorage.getItem(sessionKey());
    if (!raw) return null;
    const parsed = JSON.parse(raw) as AppSession;
    if (!parsed?.username || !parsed?.role) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function saveSession(session: AppSession | null): void {
  if (!session) {
    window.localStorage.removeItem(sessionKey());
    return;
  }
  window.localStorage.setItem(sessionKey(), JSON.stringify(session));
}

function loadRegisteredUsers(seed: string): AppUser[] {
  try {
    const raw = window.localStorage.getItem(usersKey(seed));
    if (!raw) return [];
    const parsed = JSON.parse(raw) as StoredUsers;
    if (parsed.seed !== seed || !Array.isArray(parsed.users)) return [];
    return parsed.users.filter((user) => user?.username && user?.password && user?.role);
  } catch {
    return [];
  }
}

function saveRegisteredUsers(seed: string, users: AppUser[]): void {
  const payload: StoredUsers = { seed, users };
  window.localStorage.setItem(usersKey(seed), JSON.stringify(payload));
}

export function allUsers(model: AuthModel): AppUser[] {
  const registered = loadRegisteredUsers(model.seed || 'default');
  const seen = new Set(registered.map((user) => user.username.toLowerCase()));
  const seeded = (model.users || []).filter((user) => !seen.has(user.username.toLowerCase()));
  return [...registered, ...seeded];
}

export function roleOf(model: AuthModel, roleId: string): AppRole | null {
  return model.roles.find((role) => role.id === roleId) || null;
}

export function login(model: AuthModel, username: string, password: string): AppSession {
  const user = allUsers(model).find(
    (item) => item.username.toLowerCase() === username.trim().toLowerCase() && item.password === password,
  );
  if (!user) throw new Error('Username or password is wrong.');
  const session: AppSession = { username: user.username, name: user.name, role: user.role };
  saveSession(session);
  return session;
}

export function register(
  model: AuthModel,
  input: { username: string; password: string; name: string; role?: string },
): AppSession {
  if (!model.allowRegister) throw new Error('Registration is turned off for this app.');
  const username = input.username.trim().toLowerCase();
  const password = input.password;
  const name = input.name.trim();
  if (!/^[a-z][a-z0-9._-]{1,31}$/.test(username)) {
    throw new Error('Username must start with a letter and use letters, numbers, . _ or -.');
  }
  if (password.length < 4) throw new Error('Password must be at least 4 characters.');
  if (!name) throw new Error('Enter a display name.');
  if (allUsers(model).some((user) => user.username.toLowerCase() === username)) {
    throw new Error('That username is already taken.');
  }
  const defaultRole = model.roles.find((role) => role.defaultRegisterRole)?.id
    || model.roles.find((role) => role.id === 'employee')?.id
    || model.roles[0]?.id;
  const role = model.roles.some((item) => item.id === input.role) ? String(input.role) : defaultRole;
  if (!role) throw new Error('No role is available for new accounts.');
  // Self-serve signup is employee-level only. Admin accounts stay seeded or created by an admin.
  const safeRole = role === 'admin' && !model.roles.find((item) => item.id === 'admin' && item.defaultRegisterRole)
    ? (defaultRole || 'employee')
    : role;
  const next: AppUser = { username, password, name, role: safeRole };
  const seed = model.seed || 'default';
  saveRegisteredUsers(seed, [next, ...loadRegisteredUsers(seed)]);
  const session: AppSession = { username, name, role: safeRole };
  saveSession(session);
  return session;
}

export function logout(): void {
  saveSession(null);
}

export function canAccessPage(model: AuthModel, session: AppSession | null, pageId: string): boolean {
  if (!session) return false;
  const role = roleOf(model, session.role);
  if (!role) return false;
  if (role.pages.includes('*')) return true;
  return role.pages.includes(pageId);
}

export function canApprove(model: AuthModel, session: AppSession | null): boolean {
  if (!session) return false;
  return Boolean(roleOf(model, session.role)?.canApprove);
}

export function canCreate(model: AuthModel, session: AppSession | null): boolean {
  if (!session) return false;
  return Boolean(roleOf(model, session.role)?.canCreate);
}

export function filterRowsForSession(
  rows: Array<Record<string, unknown>>,
  model: AuthModel,
  session: AppSession | null,
): Array<Record<string, unknown>> {
  if (!session) return [];
  const role = roleOf(model, session.role);
  if (!role?.ownRecordsOnly) return rows;
  const field = model.ownerField || 'employee';
  const mine = session.name.trim().toLowerCase();
  return rows.filter((row) => String(row[field] || '').trim().toLowerCase() === mine);
}
