#!/bin/bash

# ═══════════════════════════════════════════════════════════════════════════════
# 🚀 Agentists QuickStart - Batteries Included Launcher (Mother Tmux Architecture)
# ═══════════════════════════════════════════════════════════════════════════════
# Mother tmux (alpha) = ccdash monitor for all Claude Code sessions
# Independent sessions (bravo, charlie, etc.) = Claude Code instances
# ═══════════════════════════════════════════════════════════════════════════════

set -e

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
MAGENTA='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color
BOLD='\033[1m'

# Phonetic alphabet for tmux sessions
PHONETIC_NAMES=("alpha" "bravo" "charlie" "delta" "echo" "foxtrot" "golf" "hotel" "india" "juliet" "kilo" "lima" "mike" "november" "oscar" "papa" "quebec" "romeo" "sierra" "tango" "uniform" "victor" "whiskey" "xray" "yankee" "zulu")

# Function to print colored messages
print_message() {
    local color=$1
    local message=$2
    echo -e "${color}${message}${NC}"
}

# Function to print section headers
print_header() {
    local header=$1
    echo ""
    echo -e "${CYAN}╔══════════════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║${NC} ${BOLD}${header}${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════════════════╝${NC}"
    echo ""
}

# Function to print error messages and exit
error_exit() {
    local message=$1
    print_message "$RED" "❌ ERROR: $message"
    echo ""
    print_message "$YELLOW" "💡 Troubleshooting tips:"
    echo "   1. Ensure all required tools are installed by running: .devcontainer/install-tools.sh"
    echo "   2. Check the installation report: cat .devcontainer/installation-report.md"
    echo "   3. Verify Node.js and npm are available: node --version && npm --version"
    echo "   4. For tmux issues, try: sudo apt-get install tmux"
    echo ""
    exit 1
}

# Function to check if a command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Function to find next available tmux session name (skip alpha, which is reserved for mother)
find_tmux_session() {
    for name in "${PHONETIC_NAMES[@]}"; do
        if [ "$name" != "alpha" ] && ! tmux has-session -t "$name" 2>/dev/null; then
            echo "$name"
            return 0
        fi
    done
    # If all phonetic names are taken, use a timestamp
    echo "session-$(date +%s)"
    return 0
}

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN SCRIPT START
# ═══════════════════════════════════════════════════════════════════════════════

print_header "🚀 Agentists QuickStart - Batteries Included (Mother Tmux Architecture)"

# Step 1: Check prerequisites
print_message "$BLUE" "📋 Checking prerequisites..."

# Check for Node.js
if ! command_exists node; then
    error_exit "Node.js is not installed. Please install Node.js first."
fi

# Check for npm
if ! command_exists npm; then
    error_exit "npm is not installed. Please install npm first."
fi

# Check for Go (ccdash requirement)
GO_REQUIRED_VERSION="1.21"
GO_INSTALL_VERSION="1.25.4"
GO_INSTALL_TAR="go${GO_INSTALL_VERSION}.linux-amd64.tar.gz"
GO_INSTALL_URL="https://go.dev/dl/${GO_INSTALL_TAR}"

if ! command_exists go; then
    print_message "$YELLOW" "⚠️  Go is not installed. Installing Go ${GO_INSTALL_VERSION}..."
    curl -LO "$GO_INSTALL_URL"
    sudo rm -rf /usr/local/go
    sudo tar -C /usr/local -xzf "$GO_INSTALL_TAR"
    echo 'export PATH=/usr/local/go/bin:$PATH' >> ~/.bashrc
    export PATH=/usr/local/go/bin:$PATH
    print_message "$GREEN" "✅ Go ${GO_INSTALL_VERSION} installed successfully."
fi

# Check Go version (must be >= 1.21)
GO_VERSION=$(go version | awk '{print $3}' | sed 's/go//')
GO_MAJOR=$(echo $GO_VERSION | cut -d. -f1)
GO_MINOR=$(echo $GO_VERSION | cut -d. -f2)
if [ "$GO_MAJOR" -lt 1 ] || { [ "$GO_MAJOR" -eq 1 ] && [ "$GO_MINOR" -lt 21 ]; }; then
    print_message "$RED" "❌ Go version $GO_VERSION detected. ccdash requires Go 1.21 or higher. Installing Go ${GO_INSTALL_VERSION}..."
    curl -LO "$GO_INSTALL_URL"
    sudo rm -rf /usr/local/go
    sudo tar -C /usr/local -xzf "$GO_INSTALL_TAR"
    echo 'export PATH=/usr/local/go/bin:$PATH' >> ~/.bashrc
    export PATH=/usr/local/go/bin:$PATH
    print_message "$GREEN" "✅ Go ${GO_INSTALL_VERSION} installed and configured."
    GO_VERSION=$(go version | awk '{print $3}' | sed 's/go//')
fi

# Check for tmux
if ! command_exists tmux; then
    print_message "$YELLOW" "⚠️  tmux is not installed. Attempting to install..."
    
    if command_exists apt-get; then
        if sudo apt-get install -y tmux >/dev/null 2>&1; then
            print_message "$GREEN" "✅ tmux installed successfully"
        else
            error_exit "Failed to install tmux. Please install it manually: sudo apt-get install tmux"
        fi
    else
        error_exit "tmux is not installed and automatic installation is not available on this system."
    fi
fi

# Check for claude command (Claude Code)
if ! command_exists claude; then
    print_message "$YELLOW" "⚠️  Claude Code is not installed. Attempting to install..."
    
    if npm install -g @anthropic-ai/claude-code 2>/dev/null || sudo npm install -g @anthropic-ai/claude-code 2>/dev/null; then
        print_message "$GREEN" "✅ Claude Code installed successfully"
    else
        error_exit "Failed to install Claude Code. Please install it manually: npm install -g @anthropic-ai/claude-code"
    fi
fi

# Check for claude-flow
if ! command_exists claude-flow; then
    print_message "$YELLOW" "⚠️  claude-flow is not installed. Attempting to install..."
    
    if npm install -g claude-flow@alpha 2>/dev/null || sudo npm install -g claude-flow@alpha 2>/dev/null; then
        print_message "$GREEN" "✅ claude-flow installed successfully"
    else
        error_exit "Failed to install claude-flow. Please install it manually: npm install -g claude-flow@alpha"
    fi
fi

print_message "$GREEN" "✅ All prerequisites are installed"

# Step 2: Initialize claude-flow
print_header "🌊 Claude Flow Initialization"

print_message "$CYAN" "Would you like to force reinitialize claude-flow?"
print_message "$CYAN" "This will overwrite any existing configuration."
echo ""
echo "Options:"
echo "  [y/Y] - Initialize with --force (overwrites existing config)"
echo "  [n/N] - Initialize normally (preserves existing config)"
echo "  [s/S] - Skip initialization"
echo ""
read -p "Your choice [y/n/s]: " -n 1 -r
echo ""

INIT_SUCCESS=false

case "$REPLY" in
    [yY])
        print_message "$BLUE" "🔧 Initializing claude-flow with --force..."
        if claude-flow init --force 2>/dev/null; then
            print_message "$GREEN" "✅ claude-flow initialized successfully (forced)"
            INIT_SUCCESS=true
        else
            print_message "$YELLOW" "⚠️  claude-flow initialization failed. This may be okay if it's already configured."
        fi
        ;;
    [nN])
        print_message "$BLUE" "🔧 Initializing claude-flow..."
        if claude-flow init 2>/dev/null; then
            print_message "$GREEN" "✅ claude-flow initialized successfully"
            INIT_SUCCESS=true
        else
            print_message "$YELLOW" "⚠️  claude-flow initialization failed. This may be okay if it's already configured."
        fi
        ;;
    [sS])
        print_message "$YELLOW" "⏭️  Skipping claude-flow initialization"
        ;;
    *)
        print_message "$YELLOW" "⚠️  Invalid choice. Skipping initialization."
        ;;
esac

# Step 3: Check for .mcp.json configuration
print_header "📦 MCP Configuration Check"

MCP_CONFIG_PATH="${WORKSPACE_FOLDER:-$(pwd)}/.mcp.json"
MCP_CONFIG_EXISTS=false

if [ -f "$MCP_CONFIG_PATH" ]; then
    print_message "$GREEN" "✅ Found .mcp.json configuration at: $MCP_CONFIG_PATH"
    MCP_CONFIG_EXISTS=true
else
    print_message "$YELLOW" "⚠️  No .mcp.json configuration found at: $MCP_CONFIG_PATH"
    print_message "$BLUE" "💡 Claude Code will run without MCP configuration"
fi

# Step 4: Install and ensure ccdash is available
print_header "📊 ccdash Installation (Mother Tmux Monitor)"

if ! command_exists ccdash; then
    print_message "$BLUE" "⬇️  Installing ccdash (alpha) via 'go install'..."
    if go install github.com/jedarden/ccdash/cmd/ccdash@alpha 2>/dev/null; then
        # Find where go put the binary and move it to /usr/local/bin
        GOBIN=$(go env GOBIN 2>/dev/null || true)
        GOPATH=$(go env GOPATH 2>/dev/null || true)
        if [ -n "$GOBIN" ] && [ -f "$GOBIN/ccdash" ]; then
            sudo mv "$GOBIN/ccdash" /usr/local/bin/ccdash
        elif [ -n "$GOPATH" ] && [ -f "$GOPATH/bin/ccdash" ]; then
            sudo mv "$GOPATH/bin/ccdash" /usr/local/bin/ccdash
        elif [ -f "$HOME/go/bin/ccdash" ]; then
            sudo mv "$HOME/go/bin/ccdash" /usr/local/bin/ccdash
        else
            print_message "$YELLOW" "⚠️  Installed but couldn't locate the ccdash binary. Check your Go install path."
        fi
        print_message "$GREEN" "✅ ccdash (alpha) installed to /usr/local/bin/ccdash"
    else
        print_message "$YELLOW" "⚠️  'go install' failed. Falling back to binary download..."
        CCDASH_BIN="ccdash-linux-amd64"
        CCDASH_URL="https://github.com/jedarden/ccdash/releases/download/v0.1.4/$CCDASH_BIN"
        CCDASH_SHA_URL="https://github.com/jedarden/ccdash/releases/download/v0.1.4/${CCDASH_BIN}.sha256"
        curl -LO "$CCDASH_URL" || true
        curl -LO "$CCDASH_SHA_URL" || true
        if [ -f "$CCDASH_BIN" ] && [ -f "${CCDASH_BIN}.sha256" ] && sha256sum -c "${CCDASH_BIN}.sha256" >/dev/null 2>&1; then
            chmod +x "$CCDASH_BIN"
            sudo mv "$CCDASH_BIN" /usr/local/bin/ccdash
            rm -f "${CCDASH_BIN}"
            rm -f "${CCDASH_BIN}.sha256"
            print_message "$GREEN" "✅ ccdash (fallback) installed to /usr/local/bin/ccdash"
        else
            print_message "$RED" "❌ Failed to install ccdash via go install or fallback download."
        fi
    fi
else
    print_message "$GREEN" "✅ ccdash already installed."
fi

# Clean up Go installer tarball if present
if [ -f "$GO_INSTALL_TAR" ]; then
    rm -f "$GO_INSTALL_TAR"
    print_message "$GREEN" "✅ Removed temporary Go archive: $GO_INSTALL_TAR"
fi

# Step 5: Create tmux sessions (Mother + Claude Code)
print_header "🖥️  Tmux Session Management (Mother Tmux Architecture)"

MOTHER_SESSION="alpha"
MOTHER_EXISTS=false

# Check if mother tmux (alpha) already exists
if tmux has-session -t "$MOTHER_SESSION" 2>/dev/null; then
    MOTHER_EXISTS=true
fi

if [ "$MOTHER_EXISTS" = true ]; then
    print_message "$GREEN" "✅ Mother tmux session '$MOTHER_SESSION' already exists (ccdash monitoring)"
    # Find the next available session name for Claude Code
    CLAUDE_SESSION=$(find_tmux_session)
    print_message "$BLUE" "🔍 Selected new Claude Code session: ${BOLD}$CLAUDE_SESSION${NC}"
else
    # Create mother tmux session with ccdash
    print_message "$BLUE" "📝 Creating mother tmux session: $MOTHER_SESSION (ccdash monitor)"
    if tmux new-session -d -s "$MOTHER_SESSION" "ccdash" 2>/dev/null; then
        print_message "$GREEN" "✅ Mother tmux session created with ccdash: $MOTHER_SESSION"
    else
        error_exit "Failed to create mother tmux session $MOTHER_SESSION"
    fi
    
    # Use bravo for the first Claude Code session when creating mother
    CLAUDE_SESSION="bravo"
    print_message "$BLUE" "🔍 Selected Claude Code session: ${BOLD}$CLAUDE_SESSION${NC}"
fi

# Prepare Claude Code command
if [ "$MCP_CONFIG_EXISTS" = true ]; then
    CLAUDE_CMD="claude --dangerously-skip-permissions --mcp-config $MCP_CONFIG_PATH"
    print_message "$GREEN" "✅ Launching Claude Code with MCP configuration"
else
    CLAUDE_CMD="claude --dangerously-skip-permissions"
    print_message "$YELLOW" "⚠️  Launching Claude Code without MCP configuration"
fi

# Create Claude Code session
print_message "$BLUE" "📝 Creating Claude Code tmux session: $CLAUDE_SESSION"
if tmux new-session -d -s "$CLAUDE_SESSION" "$CLAUDE_CMD" 2>/dev/null; then
    print_message "$GREEN" "✅ Claude Code launched successfully in tmux session: $CLAUDE_SESSION"
    echo ""
    print_header "📌 Session Information"
    echo -e "${GREEN}Mother tmux (monitor):${NC} ${BOLD}$MOTHER_SESSION${NC} (running ccdash)"
    echo -e "${GREEN}Claude Code session:${NC} ${BOLD}$CLAUDE_SESSION${NC}"
    echo ""
    echo "📋 Tmux Commands Reference:"
    echo "  • Attach to Claude Code:  ${CYAN}tmux attach -t $CLAUDE_SESSION${NC}"
    echo "  • Attach to monitor:      ${CYAN}tmux attach -t $MOTHER_SESSION${NC}  (view ccdash)"
    echo "  • List sessions:          ${CYAN}tmux ls${NC}"
    echo "  • New Claude Code session: ${CYAN}./start.sh${NC}  (run script again)"
else
    error_exit "Failed to create Claude Code tmux session $CLAUDE_SESSION"
fi

# Step 6: Success message
echo ""
print_header "✅ Setup Complete!"

print_message "$GREEN" "🎉 Your Batteries-Included development environment is ready!"
echo ""
echo "Resources:"
echo "  • Claude Flow Docs: https://github.com/ruvnet/claude-flow"
echo "  • Claude Code Docs: https://docs.anthropic.com/en/docs/claude-code"
echo "  • Report Issues:    https://github.com/jedarden/agentists-quickstart/issues"
echo ""

print_message "$CYAN" "Happy coding! 🚀"
