import type { Metadata } from "next";
import "./globals.css";
import { RuntimeProvider } from "@/components/RuntimeProvider";
import { Sidebar } from "@/components/Sidebar";
import { BackendNotice } from "@/components/BackendNotice";

export const metadata: Metadata = {
  title: "TradeLab — strategy research",
  description: "Status and backtest evidence for the local strategy-research backend.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen">
        <RuntimeProvider>
          <div className="flex min-h-screen">
            <Sidebar />
            <div className="min-w-0 flex-1 overflow-x-hidden pt-14 lg:pt-0">
              <BackendNotice />
              {children}
            </div>
          </div>
        </RuntimeProvider>
      </body>
    </html>
  );
}
