# shellcheck shell=bash

# Sources a shared .env, then restores what the caller exported, so per-run values win over a teammate's copy
source_env_keeping_exports() {
    # Indexed arrays, not associative ones, for macOS's bash 3.2
    local _env_names=() _env_values=() _env_name _env_i
    for _env_name in $(compgen -e); do
        _env_names+=("$_env_name")
        _env_values+=("${!_env_name}")
    done
    # shellcheck source=/dev/null
    source "$1"
    for _env_i in "${!_env_names[@]}"; do
        _env_name="${_env_names[_env_i]}"
        [[ "${!_env_name-}" == "${_env_values[_env_i]}" ]] || export "$_env_name=${_env_values[_env_i]}"
    done
}
