// Per-user Windows x64 installation. Only the FRReact source and entry binary
// are embedded. Upstream packages are pinned by SHA-256 and installed locally.
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]
[assembly: AssemblyTitle("FRReact Setup")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyInformationalVersion("1.0")]

class Setup {
    static Stream Resource(string name) {
        return Assembly.GetExecutingAssembly().GetManifestResourceStream(name);
    }

    static string Digest(Stream stream) {
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
    }

    static bool Verified(string path, string digest) {
        if (!File.Exists(path)) return false;
        using (var file = File.OpenRead(path)) return Digest(file) == digest;
    }

    static string Fetch(string cache, string pin) {
        string[] parts = pin.Split(' ');
        var url = new Uri(parts[1]);
        if (url.Scheme != "https" || (url.Host != "www.python.org" && url.Host != "files.pythonhosted.org"))
            throw new InvalidDataException("Unknown package host.");
        string name = Path.GetFileName(url.LocalPath);
        string path = Path.Combine(cache, name);
        if (Verified(path, parts[0])) return path;
        string temp = path + "." + Guid.NewGuid().ToString("N");
        try {
            using (var client = new WebClient()) {
                for (int attempt = 0; ; attempt++) {
                    try { client.DownloadFile(url, temp); break; }
                    catch (WebException) {
                        if (attempt == 2) throw;
                        Thread.Sleep(1000 * (attempt + 1));
                    }
                }
            }
            if (!Verified(temp, parts[0])) throw new InvalidDataException("SHA-256 mismatch for " + name);
            if (File.Exists(path)) File.Replace(temp, path, null);
            else File.Move(temp, path);
            return path;
        } finally { if (File.Exists(temp)) File.Delete(temp); }
    }

    static void Test(string root, string program, string args) {
        var info = new ProcessStartInfo(Path.Combine(root, program), args) {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = root,
            RedirectStandardError = true, StandardErrorEncoding = Encoding.UTF8
        };
        info.EnvironmentVariables["QT_QPA_PLATFORM"] = "offscreen";
        info.EnvironmentVariables["MPLCONFIGDIR"] = Path.Combine(root, "var", "matplotlib");
        foreach (string key in info.EnvironmentVariables.Keys.Cast<string>().ToArray())
            if (key.StartsWith("FRREACT_", StringComparison.OrdinalIgnoreCase))
                info.EnvironmentVariables.Remove(key);
        using (var p = Process.Start(info)) {
            var error = p.StandardError.ReadToEndAsync();
            if (!p.WaitForExit(180000)) { p.Kill(); throw new TimeoutException(args); }
            if (p.ExitCode != 0) throw new Exception(program + " " + args + " (" + p.ExitCode + ")\n" + error.Result);
        }
    }

    static void Shortcut(string folder, string root) {
        var shell = Type.GetTypeFromProgID("WScript.Shell");
        dynamic link = ((dynamic)Activator.CreateInstance(shell)).CreateShortcut(Path.Combine(folder, "FRReact.lnk"));
        link.TargetPath = Path.Combine(root, "bin", "frreact.exe");
        link.WorkingDirectory = root;
        link.IconLocation = link.TargetPath + ",0";
        link.WindowStyle = 7;
        link.Save();
    }

    static void Install(string target, string cache, bool check, Action<int, string> report) {
        string expected;
        using (Stream input = Resource("FRReact-source.zip")) expected = Digest(input);
        if (Directory.Exists(target)) {
            string stamp = Path.Combine(target, ".package");
            if (!File.Exists(stamp) || File.ReadAllText(stamp) != expected ||
                !File.Exists(Path.Combine(target, "bin", "frreact.exe")) ||
                !File.Exists(Path.Combine(target, "runtime", "pythonw.exe")) ||
                !File.Exists(Path.Combine(target, "frreact_desktop", "__main__.py")))
                throw new Exception("Existing files preserved. Back up and move this folder before installing:\n" + target);
        } else {
            string temp = Path.Combine(Path.GetDirectoryName(target), Path.GetRandomFileName());
            Directory.CreateDirectory(temp);
            try {
                report(1, "Extracting FRReact 1.0");
                using (Stream input = Resource("FRReact-source.zip"))
                using (var zip = new ZipArchive(input, ZipArchiveMode.Read)) zip.ExtractToDirectory(temp);
                string root = Path.Combine(temp, "FRReact");
                using (Stream input = Resource("frreact.exe"))
                using (var output = File.Create(Path.Combine(root, "bin", "frreact.exe"))) input.CopyTo(output);
                string runtime = Path.Combine(root, "runtime");
                Directory.CreateDirectory(cache);
                string[] pins = File.ReadAllLines(Path.Combine(root, "packaging", "windows-x64.lock"));
                ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
                for (int i = 0; i < pins.Length; i++) {
                    report(3 + 83 * i / pins.Length, "Preparing " + Path.GetFileName(pins[i]).Split('-')[0] +
                        "  (" + (i+1) + "/" + pins.Length + ")");
                    string path = Fetch(cache, pins[i]);
                    using (var input = File.OpenRead(path)) {
                        if (Digest(input) != pins[i].Split(' ')[0]) throw new InvalidDataException(path);
                        input.Position = 0;
                        string dest = i == 0 ? runtime : Path.Combine(runtime, "Lib", "site-packages");
                        using (var zip = new ZipArchive(input, ZipArchiveMode.Read)) zip.ExtractToDirectory(dest);
                    }
                }
                File.WriteAllText(Path.Combine(runtime, "python312._pth"),
                    "python312.zip\r\n.\r\nLib\\site-packages\r\n..\r\n..\\frreact_core\r\n..\\frreact_core\\windows_runtime\r\n",
                    Encoding.ASCII);
                // PhreeqcRM also needs the VC++ and OpenMP runtimes when the
                // command-line process has not loaded Qt. Use the pinned local copies.
                foreach (string name in new [] { "msvcp140.dll", "vcomp140.dll" })
                    File.Copy(Path.Combine(runtime, "Lib", "site-packages", "PySide6", name),
                              Path.Combine(runtime, name));
                report(88, "Checking native libraries");
                Test(root, @"runtime\python.exe", "-s -X utf8 -B -c \"import phreeqcrm, PySide6.QtWidgets, numpy, scipy, matplotlib, PIL, vtk, pyvista\"");
                report(90, "Calculating the PyGCC high-temperature tables");
                Test(root, @"runtime\python.exe", @"-s -X utf8 -B frreact_core\tools\build_pygcc_components.py frreact_core\geochemistry\runtime_assets\databases\component_ht --speq-only");
                Test(root, @"bin\frreact.exe", "chemistry ht --source PyGCC_SPEQ23 --temperature 300 --pressure-mpa 18.6 --minerals OH-");
                report(93, "Checking the desktop and numerical examples");
                Test(root, @"bin\frreact.exe", "desktop --version");
                Test(root, @"bin\frreact.exe", "verify");
                Test(root, @"bin\frreact.exe", "desktop --no-auto-scan --quit-after 2");
                if (check) {
                    Test(root, @"runtime\python.exe", "-s -X utf8 -B -m unittest tests.desktop.test_windows_runtime tests.desktop.test_component_ht");
                    report(97, "Native Windows and PyGCC checks passed.");
                }
                File.WriteAllText(Path.Combine(root, ".package"), expected);
                Directory.Move(root, target);
            } finally { if (Directory.Exists(temp)) Directory.Delete(temp, true); }
        }
        if (!check) {
            report(98, "Adding Start menu and desktop shortcuts");
            foreach (var folder in new [] { Environment.SpecialFolder.Programs, Environment.SpecialFolder.DesktopDirectory }) {
                try {
                    string path = Environment.GetFolderPath(folder);
                    if (String.IsNullOrEmpty(path)) throw new DirectoryNotFoundException(folder.ToString());
                    Shortcut(path, target);
                } catch (Exception ex) {
                    MessageBox.Show("FRReact installed, but a shortcut could not be created.\n" + ex.Message +
                        "\nOpen " + Path.Combine(target, "bin", "frreact.exe"), "FRReact 1.0",
                        MessageBoxButtons.OK, MessageBoxIcon.Warning);
                }
            }
        }
        report(100, "FRReact 1.0 is ready.");
    }

    [STAThread]
    static int Main(string[] args) {
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string cache = Path.Combine(local, "FRReactPackages");
        string target = Path.Combine(local, "FRReact");
        if (args.Length > 0) {
            if (args[0] != "--check" || args.Length > 2) return 2;
            string scratch = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName());
            Directory.CreateDirectory(scratch);
            try {
                Install(Path.Combine(scratch, "App"), args.Length == 2 ? Path.GetFullPath(args[1]) : cache,
                        true, (percent, text) => Console.WriteLine(text));
                return 0;
            } catch (Exception ex) { Console.Error.WriteLine(ex); return 1; }
            finally { Directory.Delete(scratch, true); }
        }
        Application.EnableVisualStyles();
        if (MessageBox.Show("Install FRReact 1.0 for this user?\n\n" + target +
            "\n\nSetup downloads about 250 MiB of verified Python and scientific packages. " +
            "Allow 3 GB free space. FRReact will open after installation.", "FRReact 1.0",
            MessageBoxButtons.OKCancel, MessageBoxIcon.Information) != DialogResult.OK) return 0;
        var form = new Form { Text = "FRReact 1.0", StartPosition = FormStartPosition.CenterScreen,
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath), ClientSize = new Size(460, 110),
            FormBorderStyle = FormBorderStyle.FixedDialog, ControlBox = false };
        var label = new Label { Left = 20, Top = 20, Width = 420, Height = 26, Text = "Preparing setup" };
        var bar = new ProgressBar { Left = 20, Top = 58, Width = 420, Height = 20 };
        form.Controls.AddRange(new Control[] { label, bar });
        int result = 0;
        form.Shown += async delegate {
            try {
                await Task.Run(() => Install(target, cache, false, (n, msg) => form.Invoke((Action)delegate {
                    label.Text = msg; bar.Value = n;
                })));
                Process.Start(new ProcessStartInfo(Path.Combine(target, "bin", "frreact.exe")) {
                    WorkingDirectory = target, UseShellExecute = false, CreateNoWindow = true
                });
            } catch (Exception ex) {
                result = 1;
                MessageBox.Show(form, ex.Message, "FRReact setup", MessageBoxButtons.OK, MessageBoxIcon.Error);
            } finally { form.Close(); }
        };
        Application.Run(form);
        return result;
    }
}
