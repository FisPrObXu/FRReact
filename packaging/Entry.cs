// Native counterpart of bin/frreact. All commands enter the same Python package.
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;

[assembly: AssemblyTitle("FRReact")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyInformationalVersion("1.0")]

class Entry {
    static string Quote(string value) {
        // Windows argv doubles runs of backslashes before quotes and the closing quote.
        return "\"" + Regex.Replace(value, @"(\\*)(""|$)", "$1$1$2").Replace("\"", "\\\"") + "\"";
    }

    static int Main(string[] args) {
        string root = Path.GetDirectoryName(Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location));
        bool gui = args.Length == 0;
        var start = new ProcessStartInfo(Path.Combine(root, "runtime", gui ? "pythonw.exe" : "python.exe"),
            "-s -X utf8 -B -m frreact_desktop " + string.Join(" ", args.Select(Quote)));
        start.UseShellExecute = false;
        if (gui) start.WorkingDirectory = root;
        using (Process child = Process.Start(start)) {
            if (gui) return 0;
            child.WaitForExit();
            return child.ExitCode;
        }
    }
}
