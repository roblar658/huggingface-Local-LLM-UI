using System;
using System.Collections.Generic;
using System.Collections.Specialized;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Windows.Globalization;
using Windows.Graphics.Imaging;
using Windows.Media.Ocr;
using Windows.Storage;

namespace WinOcr;

class Program
{
    private struct WordBox
    {
        public double Left;
        public double Top;
        public double Right;
        public double Bottom;
        public double Width => Math.Max(1.0, Right - Left);
        public double Height => Math.Max(1.0, Bottom - Top);
        public double CenterY => (Top + Bottom) * 0.5;
        public string Text;
    }

    static int Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        return MainAsync(args).GetAwaiter().GetResult();
    }

    static async Task<int> MainAsync(string[] args)
    {
        try
        {
            // Hurtig-modus: hent bilde direkte fra Windows utklippstavle (~70 ms, 0 Python!)
            if (args.Length >= 3 && args[0] == "--grab-clipboard")
            {
                return GrabClipboardToFiles(args[1], args[2]);
            }

            // Generer thumbnail fra en vilkårlig bildefil (brukes ved dra-og-slipp i GUI)
            if (args.Length >= 3 && args[0] == "--make-thumb")
            {
                return MakeThumbnailFromFile(args[1], args[2]);
            }

            string? filePath = null;
            string? requestedLang = null;
            bool outputJson = false;
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--json")
                {
                    outputJson = true;
                }
                else if (args[i] == "--lang" && i + 1 < args.Length)
                {
                    requestedLang = args[++i];
                }
                else if (args[i] == "--ocr" && i + 1 < args.Length)
                {
                    filePath = Path.GetFullPath(args[++i]);
                }
                else if (!args[i].StartsWith("--") && filePath == null && File.Exists(args[i]))
                {
                    filePath = Path.GetFullPath(args[i]);
                }
            }

            string? tempClipFile = null;
            if (filePath == null)
            {
                var (clipImg, dropFile) = ReadClipboardImageOrFile();
                if (clipImg != null)
                {
                    tempClipFile = Path.Combine(Path.GetTempPath(), $"ocr_clip_{Guid.NewGuid():N}.png");
                    clipImg.Save(tempClipFile, ImageFormat.Png);
                    clipImg.Dispose();
                    filePath = tempClipFile;
                }
                else if (dropFile != null)
                {
                    filePath = dropFile;
                }
            }

            if (filePath == null || !File.Exists(filePath))
            {
                Console.Error.WriteLine("INGEN_BILDE: Fant verken bildefil eller bilde i utklippstavlen.");
                return 2;
            }

            string? tempPrepFile = null;
            try
            {
                // 1. Forbehandling: auto mørk-modus invertering, kontraststrekking, oppskalering 2x-3x, hvit marg, skarphet
                var (prepPath, scaleFactor, borderPx, wasDark) = PreprocessImageForOcr(filePath);
                tempPrepFile = prepPath;

                using var softwareBitmap = await LoadSoftwareBitmapAsync(prepPath);
                var engines = BuildOcrEngines(requestedLang);
                if (engines.Count == 0)
                {
                    Console.Error.WriteLine("FEIL: Ingen OCR-språkmotor er installert på maskinen.");
                    return 3;
                }

                // 2. Kjør OCR på primærspråk (og eventuelt sekundærspråk for tospråklig Norsk+Engelsk fusjon!)
                var primaryEngine = engines[0];
                var primaryRes = await primaryEngine.engine.RecognizeAsync(softwareBitmap);
                var primaryWords = ExtractWordBoxes(primaryRes, scaleFactor, borderPx);

                List<WordBox> finalWords = primaryWords;
                if (engines.Count >= 2)
                {
                    var secRes = await engines[1].engine.RecognizeAsync(softwareBitmap);
                    var secWords = ExtractWordBoxes(secRes, scaleFactor, borderPx);
                    finalWords = FuseBilingualWords(primaryWords, engines[0].tag, secWords, engines[1].tag);
                }

                // Hvis lite tekst ble funnet og bildet IKKE ble invertert, prøv invertert som redningspass
                if (finalWords.Count == 0 && !wasDark)
                {
                    var (invPath, invScale, invBorder, _) = PreprocessImageForOcr(filePath, forceInvert: true);
                    try
                    {
                        using var invBmp = await LoadSoftwareBitmapAsync(invPath);
                        var invRes = await primaryEngine.engine.RecognizeAsync(invBmp);
                        finalWords = ExtractWordBoxes(invRes, invScale, invBorder);
                    }
                    finally
                    {
                        TryDelete(invPath);
                    }
                }

                for (int i = 0; i < finalWords.Count; i++)
                {
                    var w = finalWords[i];
                    w.Text = NormalizeNumericDashes(w.Text);
                    finalWords[i] = w;
                }

                string text = ReconstructVisualLayout(finalWords);
                text = PostProcessOcrText(text);

                if (outputJson)
                {
                    var payload = new
                    {
                        text = text,
                        boxes = finalWords.Select(w => new
                        {
                            left = Math.Round(w.Left, 2),
                            top = Math.Round(w.Top, 2),
                            right = Math.Round(w.Right, 2),
                            bottom = Math.Round(w.Bottom, 2),
                            text = w.Text,
                            score = 0.90
                        }).ToList()
                    };
                    Console.WriteLine(JsonSerializer.Serialize(payload));
                    return 0;
                }

                if (string.IsNullOrWhiteSpace(text))
                {
                    Console.Error.WriteLine("TOM_TEKST: Bildet ble analysert, men ingen tekst ble funnet.");
                    return 4;
                }

                Console.WriteLine(text);
                return 0;
            }
            finally
            {
                TryDelete(tempPrepFile);
                TryDelete(tempClipFile);
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("OCR_FEIL: " + ex.Message);
            return 1;
        }
    }

    // =========================================================================
    // 1. LYNRAKS WINDOWS UTKLIPPSTAVLE & THUMBNAIL (0 PYTHON-AVHENGIGHET!)
    // =========================================================================

    static (Image?, string?) ReadClipboardImageOrFile()
    {
        Image? clipImage = null;
        StringCollection? fileDropList = null;

        for (int attempt = 0; attempt < 4; attempt++)
        {
            var sta = new Thread(() =>
            {
                try
                {
                    if (Clipboard.ContainsImage())
                    {
                        clipImage = Clipboard.GetImage();
                    }
                    else if (Clipboard.ContainsFileDropList())
                    {
                        fileDropList = Clipboard.GetFileDropList();
                    }
                }
                catch { }
            });
            sta.SetApartmentState(ApartmentState.STA);
            sta.Start();
            sta.Join();

            if (clipImage != null || (fileDropList != null && fileDropList.Count > 0))
                break;
            Thread.Sleep(40);
        }

        string? dropFile = null;
        if (clipImage == null && fileDropList != null)
        {
            foreach (var f in fileDropList)
            {
                if (f != null && File.Exists(f) && IsImageFile(f))
                {
                    dropFile = f;
                    break;
                }
            }
        }
        return (clipImage, dropFile);
    }

    static int GrabClipboardToFiles(string destPng, string destThumbRaw)
    {
        var (clipImg, dropFile) = ReadClipboardImageOrFile();
        Bitmap? srcBmp = null;
        try
        {
            if (clipImg != null)
            {
                srcBmp = FlattenToRgb24(clipImg);
                clipImg.Dispose();
            }
            else if (dropFile != null)
            {
                using var loaded = Image.FromFile(dropFile);
                srcBmp = FlattenToRgb24(loaded);
            }

            if (srcBmp == null)
            {
                Console.Error.WriteLine("NO_IMAGE: Ingen bilde funnet i utklippstavlen.");
                return 2;
            }

            string? dir = Path.GetDirectoryName(destPng);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            srcBmp.Save(destPng, ImageFormat.Png);

            var (tw, th) = WriteThumbnailRaw(srcBmp, destThumbRaw);
            Console.WriteLine($"OK {tw} {th}");
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"ERROR: {ex.Message}");
            return 1;
        }
        finally
        {
            srcBmp?.Dispose();
        }
    }

    static int MakeThumbnailFromFile(string srcPath, string destThumbRaw)
    {
        if (!File.Exists(srcPath))
        {
            Console.Error.WriteLine($"FILE_NOT_FOUND: {srcPath}");
            return 2;
        }
        try
        {
            using var img = Image.FromFile(srcPath);
            using var rgb = FlattenToRgb24(img);
            var (tw, th) = WriteThumbnailRaw(rgb, destThumbRaw);
            Console.WriteLine($"OK {tw} {th}");
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"ERROR: {ex.Message}");
            return 1;
        }
    }

    static Bitmap FlattenToRgb24(Image src)
    {
        var bmp = new Bitmap(src.Width, src.Height, PixelFormat.Format24bppRgb);
        using (var g = Graphics.FromImage(bmp))
        {
            g.Clear(Color.White);
            g.DrawImage(src, 0, 0, src.Width, src.Height);
        }
        return bmp;
    }

    static (int, int) WriteThumbnailRaw(Bitmap src, string destThumbRaw)
    {
        int maxSide = 80;
        double ratio = Math.Min((double)maxSide / Math.Max(1, src.Width), (double)maxSide / Math.Max(1, src.Height));
        ratio = Math.Min(1.0, ratio);
        int tw = Math.Max(1, (int)Math.Round(src.Width * ratio));
        int th = Math.Max(1, (int)Math.Round(src.Height * ratio));

        using var thumb = new Bitmap(tw, th, PixelFormat.Format32bppArgb);
        using (var g = Graphics.FromImage(thumb))
        {
            g.InterpolationMode = InterpolationMode.HighQualityBicubic;
            g.CompositingQuality = CompositingQuality.HighQuality;
            g.SmoothingMode = SmoothingMode.HighQuality;
            g.DrawImage(src, 0, 0, tw, th);
        }

        var rect = new Rectangle(0, 0, tw, th);
        var bd = thumb.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        byte[] rgba = new byte[tw * th * 4];
        try
        {
            byte[] rowBuf = new byte[Math.Abs(bd.Stride)];
            for (int y = 0; y < th; y++)
            {
                Marshal.Copy(IntPtr.Add(bd.Scan0, y * bd.Stride), rowBuf, 0, rowBuf.Length);
                int dstOff = y * tw * 4;
                for (int x = 0; x < tw; x++)
                {
                    // Format32bppArgb er BGRA i minnet -> konverter til RGBA for egui
                    rgba[dstOff + x * 4 + 0] = rowBuf[x * 4 + 2];
                    rgba[dstOff + x * 4 + 1] = rowBuf[x * 4 + 1];
                    rgba[dstOff + x * 4 + 2] = rowBuf[x * 4 + 0];
                    rgba[dstOff + x * 4 + 3] = rowBuf[x * 4 + 3];
                }
            }
        }
        finally
        {
            thumb.UnlockBits(bd);
        }

        string? dir = Path.GetDirectoryName(destThumbRaw);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        using var fs = new FileStream(destThumbRaw, FileMode.Create, FileAccess.Write);
        byte[] header = Encoding.ASCII.GetBytes($"{tw},{th}\n");
        fs.Write(header, 0, header.Length);
        fs.Write(rgba, 0, rgba.Length);
        return (tw, th);
    }

    // =========================================================================
    // 2. BILDEFORBEHANDLING (MØRK-MODUS, KONTRASTSTREKK, OPPSKALERING, SKARPHET)
    // =========================================================================

    static (string prepPath, double scale, double borderPx, bool wasDark) PreprocessImageForOcr(
        string imagePath,
        bool forceInvert = false)
    {
        using var orig = Image.FromFile(imagePath);
        using var src = FlattenToRgb24(orig);
        int w = src.Width;
        int h = src.Height;

        // Analyser bakgrunnsluminans (kantpiksler + globalt histogram)
        var (borderMedian, p02, p98) = AnalyzeLuminance(src);
        bool isDark = forceInvert || borderMedian < 120;
        bool isLowContrast = (p98 - p02) < 155;

        // Steg A: Konverter til ren kontrastforsterket gråskala (og inverter mørk modus -> sort tekst på hvit bakgrunn!)
        using var enhanced = EnhanceGrayscale(src, isDark, isLowContrast, p02, p98);

        // Steg B: Adaptiv oppskalering slik at små skrifter (10-14px) og kodesnutter blir 28-40px for WinOCR
        double scale = 1.0;
        if (h < 140 || w < 480)
            scale = 3.0;
        else if (h < 720 || w < 1500)
            scale = 2.0;
        else if (h < 1100 && w < 2200)
            scale = 1.5;

        // Hold innenfor Windows.Media.Ocr sin maksgrense (~3600px trygt)
        int maxAllowed = 3600;
        if (w * scale > maxAllowed || h * scale > maxAllowed)
        {
            scale = Math.Min((double)maxAllowed / Math.Max(1, w), (double)maxAllowed / Math.Max(1, h));
            scale = Math.Max(1.0, scale);
        }

        int borderPx = 36;
        int scaledW = Math.Max(1, (int)Math.Round(w * scale));
        int scaledH = Math.Max(1, (int)Math.Round(h * scale));
        int outW = scaledW + borderPx * 2;
        int outH = scaledH + borderPx * 2;

        using var upscaled = new Bitmap(outW, outH, PixelFormat.Format24bppRgb);
        using (var g = Graphics.FromImage(upscaled))
        {
            g.Clear(Color.White);
            g.InterpolationMode = InterpolationMode.HighQualityBicubic;
            g.PixelOffsetMode = PixelOffsetMode.HighQuality;
            g.SmoothingMode = SmoothingMode.HighQuality;
            g.DrawImage(enhanced, borderPx, borderPx, scaledW, scaledH);
        }

        // Steg C: Mild unsharp mask (skarper uskarp tekst og lavkontrast-skjermbilder uten halo)
        using var sharpened = ApplyGentleUnsharp(upscaled, isLowContrast ? 0.55f : 0.30f);

        string outPath = Path.Combine(Path.GetTempPath(), $"winocr_prep_{Guid.NewGuid():N}.png");
        sharpened.Save(outPath, ImageFormat.Png);
        return (outPath, scale, borderPx, isDark);
    }

    static (int borderMedian, int p02, int p98) AnalyzeLuminance(Bitmap bmp)
    {
        int w = bmp.Width, h = bmp.Height;
        int[] hist = new int[256];
        int[] borderHist = new int[256];
        int totalSamples = 0;
        int borderSamples = 0;

        var rect = new Rectangle(0, 0, w, h);
        var bd = bmp.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        try
        {
            int stepY = Math.Max(1, h / 200);
            int stepX = Math.Max(1, w / 200);
            byte[] row = new byte[Math.Abs(bd.Stride)];

            for (int y = 0; y < h; y += stepY)
            {
                Marshal.Copy(IntPtr.Add(bd.Scan0, y * bd.Stride), row, 0, row.Length);
                bool isBorderY = y < Math.Max(4, h / 20) || y >= h - Math.Max(4, h / 20);
                for (int x = 0; x < w; x += stepX)
                {
                    int b = row[x * 3 + 0];
                    int g = row[x * 3 + 1];
                    int r = row[x * 3 + 2];
                    int luma = (r * 77 + g * 150 + b * 29) >> 8;
                    hist[luma]++;
                    totalSamples++;
                    if (isBorderY || x < Math.Max(4, w / 20) || x >= w - Math.Max(4, w / 20))
                    {
                        borderHist[luma]++;
                        borderSamples++;
                    }
                }
            }
        }
        finally
        {
            bmp.UnlockBits(bd);
        }

        int Percentile(int[] hArr, int total, double pct)
        {
            if (total <= 0) return 128;
            int target = (int)(total * pct);
            int acc = 0;
            for (int i = 0; i < 256; i++)
            {
                acc += hArr[i];
                if (acc >= target) return i;
            }
            return 255;
        }

        int borderMed = Percentile(borderHist, borderSamples, 0.50);
        int p02 = Percentile(hist, totalSamples, 0.02);
        int p98 = Percentile(hist, totalSamples, 0.98);
        return (borderMed, p02, p98);
    }

    static Bitmap EnhanceGrayscale(Bitmap src, bool invert, bool lowContrast, int p02, int p98)
    {
        int w = src.Width, h = src.Height;
        var dst = new Bitmap(w, h, PixelFormat.Format24bppRgb);
        var rect = new Rectangle(0, 0, w, h);
        var bdSrc = src.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        var bdDst = dst.LockBits(rect, ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);

        // Bygg 256-verdi LUT for lynrask kontraststrekking + invertering + gamma
        byte[] lut = new byte[256];
        double lo = Math.Max(0, p02 - 4);
        double hi = Math.Min(255, p98 + 4);
        double span = Math.Max(16.0, hi - lo);

        for (int v = 0; v < 256; v++)
        {
            double norm = (v - lo) / span;
            if (norm < 0.0) norm = 0.0;
            if (norm > 1.0) norm = 1.0;
            if (invert) norm = 1.0 - norm;
            // Mild S-kurve / gamma ved lav kontrast slik at svak grå tekst blir mørk og bakgrunnen blir ren hvit
            if (lowContrast)
            {
                norm = Math.Pow(norm, 1.35);
            }
            else if (invert)
            {
                norm = Math.Pow(norm, 1.15);
            }
            int outV = (int)Math.Round(norm * 255.0);
            if (outV < 0) outV = 0;
            if (outV > 255) outV = 255;
            lut[v] = (byte)outV;
        }

        try
        {
            byte[] srcRow = new byte[Math.Abs(bdSrc.Stride)];
            byte[] dstRow = new byte[Math.Abs(bdDst.Stride)];
            for (int y = 0; y < h; y++)
            {
                Marshal.Copy(IntPtr.Add(bdSrc.Scan0, y * bdSrc.Stride), srcRow, 0, srcRow.Length);
                for (int x = 0; x < w; x++)
                {
                    int b = srcRow[x * 3 + 0];
                    int g = srcRow[x * 3 + 1];
                    int r = srcRow[x * 3 + 2];
                    int luma = (r * 77 + g * 150 + b * 29) >> 8;
                    byte c = lut[luma];
                    dstRow[x * 3 + 0] = c;
                    dstRow[x * 3 + 1] = c;
                    dstRow[x * 3 + 2] = c;
                }
                Marshal.Copy(dstRow, 0, IntPtr.Add(bdDst.Scan0, y * bdDst.Stride), dstRow.Length);
            }
        }
        finally
        {
            src.UnlockBits(bdSrc);
            dst.UnlockBits(bdDst);
        }
        return dst;
    }

    static Bitmap ApplyGentleUnsharp(Bitmap src, float amount)
    {
        int w = src.Width, h = src.Height;
        var dst = new Bitmap(w, h, PixelFormat.Format24bppRgb);
        var rect = new Rectangle(0, 0, w, h);
        var bdSrc = src.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        var bdDst = dst.LockBits(rect, ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        try
        {
            int stride = Math.Abs(bdSrc.Stride);
            byte[] all = new byte[stride * h];
            Marshal.Copy(bdSrc.Scan0, all, 0, all.Length);
            byte[] outAll = new byte[stride * h];
            Buffer.BlockCopy(all, 0, outAll, 0, all.Length);

            for (int y = 1; y < h - 1; y++)
            {
                int rowPrev = (y - 1) * stride;
                int rowCur = y * stride;
                int rowNext = (y + 1) * stride;
                for (int x = 1; x < w - 1; x++)
                {
                    int o = x * 3;
                    // Bildet er allerede gråskala (R==G==B), så vi beregner på én kanal og skriver til alle tre
                    int center = all[rowCur + o];
                    int blur = (
                        all[rowPrev + o - 3] + 2 * all[rowPrev + o] + all[rowPrev + o + 3] +
                        2 * all[rowCur + o - 3] + 4 * center + 2 * all[rowCur + o + 3] +
                        all[rowNext + o - 3] + 2 * all[rowNext + o] + all[rowNext + o + 3]
                    ) >> 4;
                    int sharp = (int)Math.Round(center + amount * (center - blur));
                    if (sharp < 0) sharp = 0;
                    if (sharp > 255) sharp = 255;
                    byte b = (byte)sharp;
                    outAll[rowCur + o] = b;
                    outAll[rowCur + o + 1] = b;
                    outAll[rowCur + o + 2] = b;
                }
            }
            Marshal.Copy(outAll, 0, bdDst.Scan0, outAll.Length);
        }
        finally
        {
            src.UnlockBits(bdSrc);
            dst.UnlockBits(bdDst);
        }
        return dst;
    }

    static async Task<SoftwareBitmap> LoadSoftwareBitmapAsync(string path)
    {
        StorageFile storageFile = await StorageFile.GetFileFromPathAsync(path);
        using var stream = await storageFile.OpenAsync(FileAccessMode.Read);
        var decoder = await BitmapDecoder.CreateAsync(stream);
        return await decoder.GetSoftwareBitmapAsync(BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);
    }

    // =========================================================================
    // 3. TOSPRÅKLIG OCR (NORSK `nb` + ENGELSK `en-US`) & FUSJON PÅ BOKSNIVÅ
    // =========================================================================

    static List<(OcrEngine engine, string tag)> BuildOcrEngines(string? requestedLang)
    {
        var list = new List<(OcrEngine, string)>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void TryAdd(string tag)
        {
            if (seen.Contains(tag)) return;
            try
            {
                var eng = OcrEngine.TryCreateFromLanguage(new Language(tag));
                if (eng != null)
                {
                    list.Add((eng, tag));
                    seen.Add(tag);
                }
            }
            catch { }
        }

        if (!string.IsNullOrWhiteSpace(requestedLang))
        {
            TryAdd(requestedLang);
        }
        else
        {
            // Prioriter Norsk bokmål (`nb`) først (gir ekte æ/ø/å!), og legg til `en-US` som sekundær
            // for å redde engelske fagord og kode/matte-symboler i blandede skjermbilder!
            TryAdd("nb");
            TryAdd("en-US");
        }

        if (list.Count == 0)
        {
            var prof = OcrEngine.TryCreateFromUserProfileLanguages();
            if (prof != null)
                list.Add((prof, prof.RecognizerLanguage?.LanguageTag ?? "profile"));
        }
        if (list.Count == 0)
        {
            foreach (var lang in OcrEngine.AvailableRecognizerLanguages)
            {
                var eng = OcrEngine.TryCreateFromLanguage(lang);
                if (eng != null)
                {
                    list.Add((eng, lang.LanguageTag));
                    break;
                }
            }
        }
        return list;
    }

    static List<WordBox> ExtractWordBoxes(OcrResult res, double scale, double borderPx)
    {
        var words = new List<WordBox>();
        if (res?.Lines == null) return words;
        foreach (var line in res.Lines)
        {
            if (line.Words == null) continue;
            foreach (var w in line.Words)
            {
                string t = (w.Text ?? "").Trim();
                if (string.IsNullOrEmpty(t)) continue;
                var r = w.BoundingRect;
                words.Add(new WordBox
                {
                    Left = (r.X - borderPx) / scale,
                    Top = (r.Y - borderPx) / scale,
                    Right = (r.X + r.Width - borderPx) / scale,
                    Bottom = (r.Y + r.Height - borderPx) / scale,
                    Text = t,
                });
            }
        }
        return words;
    }

    static bool HasNorwegianChars(string s)
    {
        foreach (char c in s)
        {
            if (c is 'æ' or 'ø' or 'å' or 'Æ' or 'Ø' or 'Å') return true;
        }
        return false;
    }

    static bool HasCodeOrMathOps(string s)
    {
        foreach (char c in s)
        {
            if (c is '<' or '>' or '=' or '{' or '}' or '[' or ']' or '\\' or '&' or '|' or '!' or '≤' or '≥')
                return true;
        }
        return false;
    }

    static double BoxIoU(WordBox a, WordBox b)
    {
        double ix1 = Math.Max(a.Left, b.Left);
        double iy1 = Math.Max(a.Top, b.Top);
        double ix2 = Math.Min(a.Right, b.Right);
        double iy2 = Math.Min(a.Bottom, b.Bottom);
        double iw = Math.Max(0.0, ix2 - ix1);
        double ih = Math.Max(0.0, iy2 - iy1);
        double inter = iw * ih;
        if (inter <= 0.0) return 0.0;
        double areaA = a.Width * a.Height;
        double areaB = b.Width * b.Height;
        return inter / Math.Max(1.0, Math.Min(areaA, areaB));
    }

    /// <summary>
    /// Fusjonerer Norsk (`nb`) og Engelsk (`en-US`) WinOCR på boks-nivå:
    /// - Bevarer alltid norske bokstaver (`æ, ø, å, Æ, Ø, Å`) fra `nb`!
    /// - Fanger inn kode-symboler (`<=`, `!=`, `C:\dev`) eller ord som `nb` overså fra `en-US`!
    /// </summary>
    static List<WordBox> FuseBilingualWords(
        List<WordBox> primary, string primaryTag,
        List<WordBox> secondary, string secondaryTag)
    {
        if (secondary.Count == 0) return primary;
        if (primary.Count == 0) return secondary;

        // Sjekk om hele bildet er tydelig norskspråklig eller ren engelsk/kode
        int nbDiacritics = primary.Count(w => HasNorwegianChars(w.Text));
        bool preferSecondaryOnTie = nbDiacritics == 0 && primary.Sum(w => HasCodeOrMathOps(w.Text) ? 1 : 0) < secondary.Sum(w => HasCodeOrMathOps(w.Text) ? 1 : 0);

        var result = new List<WordBox>(primary.Count + 8);
        var usedSecondary = new bool[secondary.Count];

        foreach (var pw in primary)
        {
            int bestIdx = -1;
            double bestOv = 0.0;
            for (int j = 0; j < secondary.Count; j++)
            {
                double ov = BoxIoU(pw, secondary[j]);
                if (ov > bestOv)
                {
                    bestOv = ov;
                    bestIdx = j;
                }
            }

            if (bestIdx >= 0 && bestOv > 0.45)
            {
                usedSecondary[bestIdx] = true;
                var sw = secondary[bestIdx];

                // Beskytt mot skråstreket kode-null ('0' i Consolas/Cascadia/JetBrains Mono)
                // som norsk WinOCR feiltolker som 'Ø'/'ø' (f.eks. '100' -> 'Ieø', '0' -> 'Ø')!
                bool swHasDigit = sw.Text.Any(char.IsDigit);
                bool pwOnlySlashedZero = HasNorwegianChars(pw.Text)
                    && !pw.Text.Any(c => c is 'æ' or 'å' or 'Æ' or 'Å')
                    && (swHasDigit || pw.Text.Length <= 2);

                if (pwOnlySlashedZero && (swHasDigit || sw.Text == "0" || sw.Text == "O"))
                {
                    result.Add(sw);
                }
                else if (HasNorwegianChars(pw.Text))
                {
                    result.Add(pw);
                }
                else if (HasNorwegianChars(sw.Text))
                {
                    result.Add(sw);
                }
                else if (HasCodeOrMathOps(sw.Text) && !HasCodeOrMathOps(pw.Text))
                {
                    result.Add(sw);
                }
                else if (swHasDigit && !pw.Text.Any(char.IsDigit) && sw.Text.Length == pw.Text.Length)
                {
                    result.Add(sw);
                }
                else if (preferSecondaryOnTie && sw.Text.Length >= pw.Text.Length)
                {
                    result.Add(sw);
                }
                else
                {
                    result.Add(pw);
                }
            }
            else
            {
                result.Add(pw);
            }
        }

        // Legg til eventuelle ord/symboler som `en-US` fanget (f.eks. `<=`, `C:\dev.`), men som `nb` hoppet helt over!
        for (int j = 0; j < secondary.Count; j++)
        {
            if (usedSecondary[j]) continue;
            var sw = secondary[j];
            bool overlapsAny = false;
            foreach (var rw in result)
            {
                if (BoxIoU(rw, sw) > 0.25)
                {
                    overlapsAny = true;
                    break;
                }
            }
            if (!overlapsAny)
            {
                result.Add(sw);
            }
        }

        return result;
    }

    // =========================================================================
    // 4. 2D PROPORSJONAL ROMLIG LAYOUT-REKONSTRUKSJON (BÅDE BREDDE OG HØYDE!)
    // =========================================================================

    static double Median(List<double> vals)
    {
        if (vals.Count == 0) return 0.0;
        vals.Sort();
        int mid = vals.Count / 2;
        return vals.Count % 2 == 1 ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
    }

    static string ReconstructVisualLayout(List<WordBox> words)
    {
        if (words.Count == 0) return "";

        var sorted = words.OrderBy(w => w.Top).ThenBy(w => w.Left).ToList();
        var rows = new List<List<WordBox>>();

        foreach (var wb in sorted)
        {
            List<WordBox>? bestRow = null;
            double bestScore = 0.0;

            foreach (var row in rows)
            {
                double rTop = row.Min(x => x.Top);
                double rBot = row.Max(x => x.Bottom);
                double rH = Math.Max(1.0, rBot - rTop);
                double ovTop = Math.Max(wb.Top, rTop);
                double ovBot = Math.Min(wb.Bottom, rBot);
                double ovH = Math.Max(0.0, ovBot - ovTop);
                double minH = Math.Min(wb.Height, rH);
                double ratio = minH > 0 ? ovH / minH : 0.0;

                double rowCenterY = row.Average(x => x.CenterY);
                bool centerClose = Math.Abs(wb.CenterY - rowCenterY) <= minH * 0.65;

                if (ratio > 0.32 || centerClose)
                {
                    double score = ratio + (centerClose ? 0.25 : 0.0);
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestRow = row;
                    }
                }
            }

            if (bestRow != null)
                bestRow.Add(wb);
            else
                rows.Add(new List<WordBox> { wb });
        }

        // Beregn robuste rad-statistikker (median center_y og median høyde per rad)
        var rowStats = new List<(List<WordBox> boxes, double cy, double h, double top, double bot)>(rows.Count);
        foreach (var row in rows)
        {
            row.Sort((a, b) => a.Left.CompareTo(b.Left));
            double cy = Median(row.Select(b => b.CenterY).ToList());
            double h = Math.Max(1.0, Median(row.Select(b => b.Height).ToList()));
            rowStats.Add((row, cy, h, cy - 0.5 * h, cy + 0.5 * h));
        }
        rowStats.Sort((a, b) => a.cy.CompareTo(b.cy));

        // 1. Estimer median bokstavhøyde og tegnbredde (charW) i originale piksler
        double medH = rowStats.Count >= 3
            ? Median(rowStats.Select(r => r.h).ToList())
            : Median(words.Select(w => w.Height).ToList());
        medH = Math.Max(6.0, medH);

        var perChar = new List<double>();
        foreach (var w in words)
        {
            int len = w.Text.Length;
            if (len >= 3) perChar.Add(w.Width / len);
        }
        if (perChar.Count == 0)
        {
            foreach (var w in words)
            {
                int len = w.Text.Length;
                if (len >= 2) perChar.Add(w.Width / len);
            }
        }

        double charW;
        if (perChar.Count > 0)
        {
            charW = Math.Clamp(Median(perChar), Math.Max(4.5, medH * 0.42), medH * 0.98);
        }
        else
        {
            double medW = Median(words.Select(w => w.Width).ToList());
            charW = Math.Clamp(medW * 1.25, Math.Max(4.5, medH * 0.50), medH * 0.95);
        }

        double globalMinX = words.Min(w => w.Left);
        double globalMaxX = words.Max(w => w.Right);
        double rawCols = (globalMaxX - globalMinX) / charW;
        const double maxGridCols = 110.0;
        double gridCharW = rawCols <= maxGridCols
            ? charW
            : (globalMaxX - globalMinX) / maxGridCols;

        // 2. Kolonne-snapping av venstreankere (eliminerer 1-3 px detektor-jitter på vertikalt justerte kolonner!)
        var anchorXs = new List<double>();
        foreach (var r in rowStats)
        {
            if (r.boxes.Count == 0) continue;
            anchorXs.Add(r.boxes[0].Left);
            for (int j = 1; j < r.boxes.Count; j++)
            {
                double hGap = r.boxes[j].Left - r.boxes[j - 1].Right;
                if (hGap > charW * 1.75)
                    anchorXs.Add(r.boxes[j].Left);
            }
        }
        anchorXs.Sort();
        var snappedClusters = new List<(double minX, double maxX, double medX)>();
        double snapTol = charW * 0.45;
        int idxA = 0;
        while (idxA < anchorXs.Count)
        {
            var group = new List<double> { anchorXs[idxA] };
            double startX = anchorXs[idxA];
            idxA++;
            while (idxA < anchorXs.Count && anchorXs[idxA] - startX <= snapTol)
            {
                group.Add(anchorXs[idxA]);
                idxA++;
            }
            snappedClusters.Add((group[0], group[^1], Median(group)));
        }

        double SnapX(double x)
        {
            foreach (var c in snappedClusters)
            {
                if (x >= c.minX - 0.5 && x <= c.maxX + 0.5)
                    return c.medX;
            }
            return x;
        }
        double snappedGlobalMinX = Math.Min(globalMinX, snappedClusters.Count > 0 ? snappedClusters[0].medX : globalMinX);

        // 3. Estimer vertikal linjeavstand (linePitch) for eksakt proporsjonal høydebevaring
        var normalDys = new List<double>();
        for (int i = 1; i < rowStats.Count; i++)
        {
            double dy = rowStats[i].cy - rowStats[i - 1].cy;
            if (dy >= medH * 0.85 && dy <= medH * 2.65)
                normalDys.Add(dy);
        }
        double linePitch;
        if (normalDys.Count > 0)
        {
            double minDy = normalDys.Min();
            var unitCluster = normalDys.Where(d => d <= minDy * 1.38).ToList();
            linePitch = Median(unitCluster);
        }
        else
        {
            linePitch = Math.Max(10.0, medH * 1.55);
        }

        var lines = new List<string>();
        for (int i = 0; i < rowStats.Count; i++)
        {
            var cur = rowStats[i];
            if (i > 0)
            {
                var prev = rowStats[i - 1];
                double effectiveDy = Math.Max(prev.h, cur.h) > 1.45 * Math.Min(prev.h, cur.h)
                    ? Math.Max(0.0, cur.top - prev.bot) + Math.Min(prev.h, cur.h)
                    : (cur.cy - prev.cy);

                double ratio = effectiveDy / Math.Max(1.0, linePitch);
                if (ratio >= 1.52)
                {
                    int blanks = Math.Clamp((int)Math.Round(ratio) - 1, 1, 12);
                    for (int b = 0; b < blanks; b++)
                        lines.Add("");
                }
            }

            var rowSb = new StringBuilder();
            int curCol = 0;
            WordBox? prevBox = null;

            foreach (var wb in cur.boxes)
            {
                if (!prevBox.HasValue)
                {
                    double xSnap = SnapX(wb.Left);
                    double indentPx = Math.Max(0.0, xSnap - snappedGlobalMinX);
                    if (indentPx > charW * 0.75 && rowStats.Count >= 2)
                    {
                        int targetCol = Math.Clamp((int)Math.Round(indentPx / gridCharW), 1, 110);
                        rowSb.Append(' ', targetCol);
                        curCol = targetCol;
                    }
                }
                else
                {
                    double hGap = wb.Left - prevBox.Value.Right;
                    if (hGap > charW * 1.75)
                    {
                        double xSnap = SnapX(wb.Left);
                        int targetCol = (int)Math.Round(Math.Max(0.0, xSnap - snappedGlobalMinX) / gridCharW);
                        int spaces = targetCol > curCol + 1
                            ? Math.Min(80, targetCol - curCol)
                            : Math.Clamp((int)Math.Round(hGap / gridCharW), 2, 80);
                        rowSb.Append(' ', spaces);
                        curCol += spaces;
                    }
                    else if (hGap > charW * 0.18)
                    {
                        char prevEnd = prevBox.Value.Text[^1];
                        char curStart = wb.Text[0];
                        if (prevEnd == '-' && char.IsDigit(curStart) && hGap <= charW * 0.45)
                        {
                            // Klistre minus-tegn rett foran tall (- 4 -> -4)
                        }
                        else
                        {
                            rowSb.Append(' ');
                            curCol += 1;
                        }
                    }
                    else
                    {
                        char prevEnd = prevBox.Value.Text[^1];
                        char curStart = wb.Text[0];
                        bool glue = curStart is '.' or ',' or ';' or ':' or ')' or ']' or '}' or '?' or '!'
                                    || prevEnd is '(' or '[' or '{' or '\\' or '/'
                                    || (prevEnd == '-' && char.IsDigit(curStart));
                        if (!glue)
                        {
                            rowSb.Append(' ');
                            curCol += 1;
                        }
                    }
                }

                rowSb.Append(wb.Text);
                curCol += wb.Text.Length;
                prevBox = wb;
            }

            lines.Add(rowSb.ToString().TrimEnd());
        }

        // Trim kun tomme linjer i topp/bunn (bevar med vilje innrykk på rad 1 i 2D-rutenett!)
        while (lines.Count > 0 && string.IsNullOrEmpty(lines[0])) lines.RemoveAt(0);
        while (lines.Count > 0 && string.IsNullOrEmpty(lines[^1])) lines.RemoveAt(lines.Count - 1);
        return string.Join(Environment.NewLine, lines);
    }

    static string NormalizeNumericDashes(string text)
    {
        if (string.IsNullOrEmpty(text)) return text;
        // Konverter tankestrek / minus-Unicode før tall til ASCII '-' (f.eks. "—4" -> "-4")
        return Regex.Replace(text, @"(?<!\w)[\u2012\u2013\u2014\u2015\u2212](?=\d)", "-");
    }

    static string PostProcessOcrText(string text)
    {
        if (string.IsNullOrEmpty(text)) return text;
        text = NormalizeNumericDashes(text);
        // Fiks vanlige OCR-artefakter i kode/tall: "else o." -> "else 0.", "= o;" -> "= 0;"
        text = Regex.Replace(text, @"\b(else|return)[ \t]+[oO]\b(?=[.;, \t]|$)", "$1 0");
        text = Regex.Replace(text, @"=[ \t]*[oO][ \t]*;", "= 0;");
        // Fiks enkeltmellomrom før skilletegn (kun horisontalt, aldri på tvers av linjer eller kolonner!)
        text = Regex.Replace(text, @"(?<=\w) ([,;:.?!])(?=[ \t]|$)", "$1");
        return text;
    }

    static void TryDelete(string? path)
    {
        if (string.IsNullOrEmpty(path)) return;
        try { if (File.Exists(path)) File.Delete(path); } catch { }
    }

    static bool IsImageFile(string path)
    {
        var ext = Path.GetExtension(path).ToLowerInvariant();
        return ext is ".png" or ".jpg" or ".jpeg" or ".bmp" or ".webp" or ".gif" or ".tiff";
    }
}
