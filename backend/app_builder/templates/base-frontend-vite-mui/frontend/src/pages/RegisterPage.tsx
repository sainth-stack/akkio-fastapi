import { FormEvent, useMemo, useState } from 'react';
import { Link as RouterLink, Navigate, useNavigate } from 'react-router-dom';
import {
  Alert,
  Box,
  Button,
  Link,
  MenuItem,
  Paper,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { authModelOf, loadSession, register } from '../auth/appAuth';
import { useAppDefinition } from '../renderer/useAppDefinition';

export default function RegisterPage() {
  const { definition } = useAppDefinition();
  const model = authModelOf(definition);
  const navigate = useNavigate();
  const registerRoles = useMemo(
    () => (model?.roles || []).filter((role) => role.id !== 'admin' || role.defaultRegisterRole),
    [model],
  );
  const [username, setUsername] = useState('');
  const [name, setName] = useState('');
  const [password, setPassword] = useState('');
  const [role, setRole] = useState(registerRoles[0]?.id || 'employee');
  const [error, setError] = useState('');

  if (!definition || !model || !model.allowRegister) {
    return <Navigate to="/login" replace />;
  }
  if (loadSession()) {
    return <Navigate to="/" replace />;
  }

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    setError('');
    try {
      register(model, { username, password, name, role });
      navigate('/', { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not create the account.');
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
          Create account
        </Typography>
        <Typography variant="body2" color="text.secondary" sx={{ mt: 0.5, mb: 2.5 }}>
          Join {definition.meta.appName}
        </Typography>
        <Stack spacing={2}>
          <TextField
            label="Display name"
            value={name}
            onChange={(event) => setName(event.target.value)}
            helperText="Used on your records (for example, timesheet employee name)"
            autoFocus
            fullWidth
          />
          <TextField
            label="Username"
            value={username}
            onChange={(event) => setUsername(event.target.value)}
            autoComplete="username"
            fullWidth
          />
          <TextField
            label="Password"
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            autoComplete="new-password"
            fullWidth
          />
          {registerRoles.length > 1 ? (
            <TextField
              select
              label="Role"
              value={role}
              onChange={(event) => setRole(event.target.value)}
              fullWidth
            >
              {registerRoles.map((item) => (
                <MenuItem key={item.id} value={item.id}>{item.label}</MenuItem>
              ))}
            </TextField>
          ) : null}
          {error ? <Alert severity="error">{error}</Alert> : null}
          <Button type="submit" variant="contained" size="large">
            Register
          </Button>
          <Typography variant="body2" color="text.secondary">
            Already have an account?{' '}
            <Link component={RouterLink} to="/login" underline="hover">
              Sign in
            </Link>
          </Typography>
        </Stack>
      </Paper>
    </Box>
  );
}
