package status

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/pelletier/go-toml/v2"
)

const (
	defaultListenHost = "0.0.0.0"
	defaultListenPort = 8080
)

type tomlConfig struct {
	ListenHost *string `toml:"listen_host"`
	ListenPort *int    `toml:"listen_port"`
}

// ResolveBaseURL determines the target server base URL using the same precedence
// as the Python CLI: CLI flags > DROVE_LISTEN_* env vars > TOML config > defaults.
// A 0.0.0.0 host is rewritten to 127.0.0.1 for client connections.
func ResolveBaseURL(configPath, hostFlag string, portFlag int, getenv func(string) string) (string, error) {
	if getenv == nil {
		getenv = os.Getenv
	}

	host := defaultListenHost
	port := defaultListenPort

	cfgPath, err := resolveConfigPath(configPath, getenv)
	if err != nil {
		return "", err
	}
	if cfgPath != "" {
		data, err := os.ReadFile(cfgPath)
		if err != nil {
			if !errors.Is(err, os.ErrNotExist) {
				return "", fmt.Errorf("read config %q: %w", cfgPath, err)
			}
		} else {
			var parsed tomlConfig
			if err := toml.Unmarshal(data, &parsed); err != nil {
				return "", fmt.Errorf("parse config %q: %w", cfgPath, err)
			}
			if parsed.ListenHost != nil && *parsed.ListenHost != "" {
				host = *parsed.ListenHost
			}
			if parsed.ListenPort != nil {
				port = *parsed.ListenPort
			}
		}
	}

	if envHost := getenv("DROVE_LISTEN_HOST"); envHost != "" {
		host = envHost
	}
	if envPort := strings.TrimSpace(getenv("DROVE_LISTEN_PORT")); envPort != "" {
		p, err := strconv.Atoi(envPort)
		if err != nil || p <= 0 || p > 65535 {
			return "", fmt.Errorf("invalid DROVE_LISTEN_PORT %q", envPort)
		}
		port = p
	}

	if hostFlag != "" {
		host = hostFlag
	}
	if portFlag > 0 {
		port = portFlag
	}
	if port <= 0 || port > 65535 {
		return "", fmt.Errorf("invalid port %d", port)
	}

	base := fmt.Sprintf("http://%s:%d", host, port)
	return strings.Replace(base, "//0.0.0.0:", "//127.0.0.1:", 1), nil
}

func resolveConfigPath(configFlag string, getenv func(string) string) (string, error) {
	if configFlag != "" {
		return expandHome(configFlag)
	}
	if envCfg := strings.TrimSpace(getenv("DROVE_CONFIG")); envCfg != "" {
		return expandHome(envCfg)
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", nil
	}
	return filepath.Join(home, ".config", "drove", "config.toml"), nil
}

func expandHome(path string) (string, error) {
	if path == "~" || strings.HasPrefix(path, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		if path == "~" {
			return home, nil
		}
		return filepath.Join(home, path[2:]), nil
	}
	return path, nil
}
