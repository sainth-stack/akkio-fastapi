import { FormEvent, useState } from 'react';
import { Link as RouterLink, Navigate, useNavigate } from 'react-router-dom';
import {
  Alert,
  Box,
  Button,
  Link,
  Paper,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { authModelOf, loadSession, login } from '../auth/appAuth';
import { useAppDefinition } from '../renderer/useAppDefinition';

export default function LoginPage() {
  const { definition } = useAppDefinition();
  const model = authModelOf(definition);
  const navigate = useNavigate();
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');

  if (!definition || !model) {
    return <Navigate to="/" replace />;
  }
  if (loadSession()) {
    return <Navigate to="/" replace />;
  }

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    setError('');
    try {
      login(model, username, password);
      navigate('/', { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not sign in.');
    }
  };

  return (
    <Box
      sx={{
        minHeight: '100vh',
        display: 'grid',
        placeItems: 'center',
        px: 2,
        background: (theme) =>
          `linear-gradient(160deg, ${theme.palette.background.default} 0%, ${theme.palette.primary.light}22 100%)`,
      }}
    >
      <Paper component="form" onSubmit={onSubmit} elevation={0} sx={{ width: '100%', maxWidth: 420, p: 3.5, borderRadius: 3, border: '1px solid', borderColor: 'divider' }}>
        <Typography variant="h5" fontWeight={700} letterSpacing="-0.02em">
          {definition.meta.appName}
        </Typography>
        <Typography variant="body2" color="text.secondary" sx={{ mt: 0.5, mb: 2.5 }}>
          Sign in to continue
        </Typography>
        <Stack spacing={2}>
          <TextField
            label="Username"
            value={username}
            onChange={(event) => setUsername(event.target.value)}
            autoComplete="username"
            autoFocus
            fullWidth
          />
          <TextField
            label="Password"
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            autoComplete="current-password"
            fullWidth
          />
          {error ? <Alert severity="error">{error}</Alert> : null}
          <Button type="submit" variant="contained" size="large" disabled={!username.trim() || !password}>
            Sign in
          </Button>
          {model.allowRegister ? (
            <Typography variant="body2" color="text.secondary">
              New here?{' '}
              <Link component={RouterLink} to="/register" underline="hover">
                Create an account
              </Link>
            </Typography>
          ) : null}
          {model.demoHint ? (
            <Alert severity="info" sx={{ '& .MuiAlert-message': { width: '100%' } }}>
              <Typography variant="caption" component="div" sx={{ whiteSpace: 'pre-wrap' }}>
                {model.demoHint}
              </Typography>
            </Alert>
          ) : null}
        </Stack>
      </Paper>
    </Box>
  );
}
