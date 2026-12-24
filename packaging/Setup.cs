// Windows installer. The desktop and scientific backend share one Linux tree.
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;

class Setup {
    static Stream Resource(string name) {
        return Assembly.GetExecutingAssembly().GetManifestResourceStream(name);
    }

    static void Run(bool check) {
        string wsl = Path.Combine(Environment.SystemDirectory, "wsl.exe");
        if (!File.Exists(wsl)) throw new Exception("Install WSL 2 with Ubuntu 24.04 first.");
        string code;
        using (StreamReader reader = new StreamReader(Resource("launch.py"))) {
            code = Convert.ToBase64String(Encoding.UTF8.GetBytes(reader.ReadToEnd()));
        }
        string expected;
        using (var stream = Resource("FRReact.tar.gz"))
        using (var sha = SHA256.Create()) {
            expected = BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
        }
        // No user data or filesystem path is interpolated into a shell command.
        var psi = new ProcessStartInfo(wsl, "--cd ~ --exec python3 -I -c \"import base64;exec(base64.b64decode('" +
              code + "'))\" --wsl-package " + expected + (check ? " --check" : ""));
        psi.UseShellExecute = false;
        psi.RedirectStandardInput = true;
        using (var p = Process.Start(psi)) {
            using (var input = Resource("FRReact.tar.gz"))
            using (var pipe = p.StandardInput.BaseStream) input.CopyTo(pipe);
            p.WaitForExit();
            if (p.ExitCode != 0) throw new Exception("Ubuntu setup failed. Check your default WSL distribution, Python and the messages above.");
        }
        if (check) return;
        var dir = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
        string link = Path.Combine(dir, "FRReact (WSL).lnk");
        string icons = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "FRReact");
        Directory.CreateDirectory(icons);
        string icon = Path.Combine(icons, "FRReact.ico");
        using (var input = Resource("FRReact.ico"))
        using (var output = File.Create(icon)) input.CopyTo(output);
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic shortcut = shell.CreateShortcut(link);
        shortcut.TargetPath = wsl;
        shortcut.Arguments = "--cd ~ --exec bash .local/share/frreact/bin/frreact desktop";
        shortcut.WorkingDirectory = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        shortcut.IconLocation = icon + ",0";
        shortcut.Description = "FRReact Research Workbench (WSL 2)";
        shortcut.Save();
        Console.WriteLine("Open FRReact (WSL) from the Windows Start menu.");
    }

    static int Main(string[] args) {
        bool check = args.Length == 1 && args[0] == "--check";
        try {
            if (!check) {
                Console.WriteLine("FRReact per-user setup (preview). Requires Ubuntu 24.04 in WSL 2 with WSLg, Python 3.12, python3-venv, openmpi-bin and Qt runtime libraries.");
                Console.WriteLine("Downloads desktop dependencies from PyPI and adds a Start menu shortcut. No solver libraries or research projects included.");
                Console.Write("Install into ~/.local/share/frreact in your default WSL distribution? [y/N] ");
                if (!String.Equals(Console.ReadLine(), "y", StringComparison.OrdinalIgnoreCase)) return 1;
            }
            Run(check);
            return 0;
        } catch (Exception e) {
            Console.Error.WriteLine(e.Message);
            return 1;
        } finally {
            if (!check) {
                Console.WriteLine("Press Enter to close.");
                Console.ReadLine();
            }
        }
    }
}
