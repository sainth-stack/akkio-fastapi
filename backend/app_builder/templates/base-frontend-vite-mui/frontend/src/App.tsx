import { useEffect, useMemo, useState } from 'react';
import { CssBaseline, ThemeProvider } from '@mui/material';
import { Navigate, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import AppShell from './components/ui/AppShell';
import PageRenderer from './renderer/PageRenderer';
import PredictPage from './pages/PredictPage';
import ObservabilityPage from './pages/ObservabilityPage';
import CreateTicketPage from './pages/CreateTicketPage';
import SimilarTicketsPage from './pages/SimilarTicketsPage';
import LoginPage from './pages/LoginPage';
import RegisterPage from './pages/RegisterPage';
import { AppDefinitionProvider, useAppDefinition } from './renderer/useAppDefinition';
import { createAppTheme } from './theme/createAppTheme';
import AppChatAssistant from './components/chat/AppChatAssistant';
import { reviewModelOf } from './renderer/reviewStore';
import {
  authModelOf,
  canAccessPage,
  loadSession,
  logout,
  roleOf,
  type AppSession,
} from './auth/appAuth';
import {
  isCreateTicketNavItem,
  isObservabilityNavItem,
  isPredictNavItem,
  isSimilarTicketsNavItem,
  resolveActiveNavItem,
} from './renderer/navMatch';

function useAppSession(enabled: boolean) {
  const [session, setSession] = useState<AppSession | null>(() => (enabled ? loadSession() : null));
  useEffect(() => {
    setSession(enabled ? loadSession() : null);
  }, [enabled]);
  return {
    session,
    refresh: () => setSession(enabled ? loadSession() : null),
    clear: () => {
      logout();
      setSession(null);
    },
  };
}

function AppShellLayout() {
  const { definition } = useAppDefinition();
  const location = useLocation();
  const navigate = useNavigate();
  const auth = authModelOf(definition);
  const { session, clear } = useAppSession(Boolean(auth));

  const nav = useMemo(() => {
    if (!definition) return [];
    const seen = new Set<string>();
    const items: typeof definition.navigation = [];
    for (const n of definition.navigation) {
      if (seen.has(n.pageId)) continue;
      seen.add(n.pageId);
      items.push(n);
    }
    return items
      .filter((n) => !/\brag(\s+chat)?\b/i.test(`${n.label} ${n.pageId}`))
      .filter((n) => !auth || canAccessPage(auth, session, n.pageId))
      .map((n) => ({
        label: n.label,
        path: n.path,
        icon: n.icon,
        pageId: n.pageId,
        group: n.group,
        badge: n.badge,
      }));
  }, [auth, definition, session]);

  if (!definition) return null;
  if (auth && !session) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }

  const activeNav = resolveActiveNavItem(
    definition.navigation.map((n) => ({ label: n.label, path: n.path, pageId: n.pageId })),
    location.pathname,
  );
  const page = definition.pages.find((p) => p.id === activeNav?.pageId);
  // Block deep links to pages this role cannot open (nav alone is not enough).
  if (auth && session && activeNav?.pageId && !canAccessPage(auth, session, activeNav.pageId)) {
    const fallback = nav[0]?.path || '/';
    return <Navigate to={fallback} replace />;
  }

  const shellVariant =
    definition.theme?.shellVariant === 'brand' ? 'brand' : 'light';
  const roleLabel = auth && session ? roleOf(auth, session.role)?.label || session.role : '';

  return (
    <>
      <AppShell
        navItems={nav}
        appName={definition.meta.appName}
        pageTitle={activeNav?.label || page?.title}
        shellVariant={shellVariant}
        userLabel={session ? `${session.name}${roleLabel ? ` · ${roleLabel}` : ''}` : undefined}
        onLogout={auth ? () => {
          clear();
          navigate('/login', { replace: true });
        } : undefined}
      />
      {/* Review apps answer questions next to the review, where the document is known. */}
      {reviewModelOf(definition) ? null : (
        <AppChatAssistant definition={definition} pageId={page?.id} pageTitle={page?.title} />
      )}
    </>
  );
}

function AppRoutes() {
  const { definition, loading, error } = useAppDefinition();
  const auth = authModelOf(definition);

  const theme = useMemo(
    () => createAppTheme(definition?.theme as Record<string, string> | undefined),
    [definition?.theme],
  );

  if (loading && !definition) {
    return null;
  }
  if (error || !definition) {
    return <div style={{ padding: 24 }}>Failed to load app definition.</div>;
  }

  const defaultPath = definition.navigation[0]?.path ?? '/';

  const routesNav = useMemo(() => {
    const seen = new Set<string>();
    return definition.navigation.filter((n) => {
      if (/\brag(\s+chat)?\b/i.test(`${n.label} ${n.pageId}`)) return false;
      if (seen.has(n.pageId)) return false;
      seen.add(n.pageId);
      return true;
    });
  }, [definition.navigation]);

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <Routes>
        {auth ? (
          <>
            <Route path="/login" element={<LoginPage />} />
            {auth.allowRegister ? <Route path="/register" element={<RegisterPage />} /> : null}
          </>
        ) : null}
        <Route element={<AppShellLayout />}>
          {routesNav.map((item) => (
            <Route
              key={item.pageId}
              path={item.path}
              element={
                isPredictNavItem(item) ? (
                  <PredictPage />
                ) : isObservabilityNavItem(item) ? (
                  <ObservabilityPage />
                ) : isCreateTicketNavItem(item) ? (
                  <CreateTicketPage />
                ) : isSimilarTicketsNavItem(item) ? (
                  <SimilarTicketsPage />
                ) : (
                  <PageRenderer pageId={item.pageId} />
                )
              }
            />
          ))}
          <Route path="*" element={<Navigate to={defaultPath} replace />} />
        </Route>
      </Routes>
    </ThemeProvider>
  );
}

export default function App() {
  return (
    <AppDefinitionProvider>
      <AppRoutes />
    </AppDefinitionProvider>
  );
}
